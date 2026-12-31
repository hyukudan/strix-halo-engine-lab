#pragma once

#include "strix/serve/startup_phases.hpp"
#include "strix/serve/startup_warmup.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/profile/decline.hpp"
#include "strix/spec/round_receipt.hpp"

#include "strix/device_allocation_error.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/serve/mixed_forward.hpp"
#include "strix/session/prefill_arena.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/resident_window_policy.hpp"
#include "strix/serve/slot_windows.hpp"
#include "strix/serve/stepped_prompt.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#include <algorithm>
#include <concepts>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <array>
#include <vector>

namespace strix::serve {

// Bind a resident decoder with fixed logical KV slots to the greedy cohort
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
    // The lane's token stream at a chain start or resume (CohortBackend::lane_observe_stream). Default: ignored.
    virtual void observe_stream(std::uint32_t /*lane*/, std::span<const std::uint32_t> /*stream*/) {}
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
    [[nodiscard]] virtual std::optional<spec::RoundDeviceTimes> resident_round_device_times() const { return std::nullopt; }
    // A served drafter may also supply the ordinary verify planner's round proposals.
    [[nodiscard]] virtual bool round_drafts() const { return false; }
    [[nodiscard]] virtual bool proposes_in_round() const { return false; }
    // Reserve the eligible draft lanes for the eager serving policy.
    virtual void prepare_round_drafts(unsigned) {}
    virtual void release_round_draft_lane(std::uint32_t) {}
    virtual void set_resident_lane_count(unsigned) {}
    virtual void report_round_draft_memory(std::string_view) const {}
    // The binding's counters over the busy window that just closed (CohortBackend::run_window_receipt).
    [[nodiscard]] virtual std::string run_window_receipt() { return {}; }
    virtual void admit_round_draft_lane(std::uint32_t) {}
    [[nodiscard]] virtual bool round_draft_ready(std::uint32_t, std::uint64_t) const { return true; }
    [[nodiscard]] virtual bool wide_draft_eligible(std::uint64_t) const { return true; }
    virtual bool reserve_resident_round(std::span<CohortProposal>) { return false; }
    // STRIX_SERVE_ROUND_CHAIN: a settled fixed-depth round of these windows chains with device-resident proposals.
    [[nodiscard]] virtual bool chains_resident_round(std::span<const session::SlotRows>) const { return false; }
    virtual void propose_round(std::span<const CohortProposal>) {}
    virtual void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>&, std::vector<double>&) {}
};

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
// STRIX_SERVE_FIXED_DEPTH: the reference rule (K drafts for every request every step, no cost gate). Unset, the
// engine's band decides (CohortConfig::fixed_depth_rows, model data: a batched round whose fixed shape, width x (K + 1)
// rows, fits the band runs fixed; 0 = no band); "1" forces it at every width, "0" keeps the incumbent policy everywhere;
// a row count of at least one two-lane fixed round (16) replaces the engine's band with that band, so a serve program
// binds its own width limit with one value ("512": every round of up to 64 live lanes drafts K, wider rounds keep the
// price). The floor guard is never consulted by a fixed round, so inside the band it cannot suspend speculation.
// An explicit setting ("1" or a band) also bypasses the per-lane acceptance trim (AdaptiveDraftPolicy::depth,
// cohort_decode.cpp rooms), which otherwise cut a K = 7 grant to 2-3 drafts per lane; the engine band keeps the trim.
// Every live lane of a batched served
// round (two or more lanes, not a wide round) is offered depth min(max_draft, K) capped only by the structural
// limits (verify budget, physical rows, the lane's window/positions/tokens); the measured lane-cost policy, the
// startup price table, the round depth chooser, the speculation floor and the acceptance trim are bypassed. Off,
// the incumbent policy runs unchanged. Scheduling only: verify keeps the target's ids.
struct FixedServeDepth {
    static constexpr auto control = "STRIX_SERVE_FIXED_DEPTH";
    static constexpr std::uint32_t depth = 7U;
    static constexpr std::uint32_t every_width = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::uint32_t min_band_rows = 2U * (depth + 1U);

    // Band rows of an explicit setting: "1" -> every width; a whole row count >= min_band_rows -> that band; any
    // other value -> 0 (off). Unset or empty (nullptr / "") is not a setting: the caller keeps the engine's band.
    [[nodiscard]] static constexpr std::uint32_t setting_band(const char* value) noexcept {
        if (value == nullptr || *value == '\0') return 0U;
        if (value[0] == '1' && value[1] == '\0') return every_width;
        std::uint64_t rows = 0U;
        for (const char* c = value; *c != '\0'; ++c) {
            if (*c < '0' || *c > '9' || rows > every_width / 10U) return 0U;
            rows = rows * 10U + static_cast<std::uint64_t>(*c - '0');
        }
        return rows >= min_band_rows && rows < every_width ? static_cast<std::uint32_t>(rows) : 0U;
    }
    // The band a round is measured against: the explicit setting (empty is off, like any value that is neither "1"
    // nor a band), else the engine's rows.
    [[nodiscard]] static constexpr std::uint32_t resolve_band(const char* value, std::uint32_t engine_rows) noexcept {
        return value == nullptr ? engine_rows : setting_band(value);
    }
    // Read once and kept as an owned copy: a later change of the process environment cannot leave it dangling.
    [[nodiscard]] static const char* setting() {
        static const std::optional<std::string> value = [] {
            const char* text = envcfg::text(control);
            return text != nullptr ? std::optional<std::string>(text) : std::optional<std::string>();
        }();
        return value ? value->c_str() : nullptr;
    }
    // Explicitly on: at every width ("1") or inside an explicit band.
    [[nodiscard]] static bool requested() {
        static const bool on = setting_band(setting()) != 0U;
        return on;
    }
    [[nodiscard]] static bool overridden() {
        static const bool set = setting() != nullptr;
        return set;
    }
    // A fixed round of an explicit row band keeps its K rows against the per-lane acceptance trim. "1" (every width,
    // bound by other presets) keeps the trim, so only a program that names its band changes that schedule.
    [[nodiscard]] static constexpr bool bypasses_trim(bool fixed_round, const char* value) noexcept {
        const auto band = setting_band(value);
        return fixed_round && band != 0U && band != every_width;
    }
    [[nodiscard]] static bool bypasses_trim(bool fixed_round) { return bypasses_trim(fixed_round, setting()); }
    // Whether a round of `width` live lanes runs the fixed depth inside `band_rows` (every_width: always).
    [[nodiscard]] static constexpr bool in_band(std::uint32_t width, std::uint32_t band_rows) noexcept {
        return band_rows != 0U && static_cast<std::uint64_t>(width) * (depth + 1U) <= band_rows;
    }
    [[nodiscard]] static bool active(std::uint32_t width, std::uint32_t band_rows) {
        return in_band(width, resolve_band(setting(), band_rows));
    }
    [[nodiscard]] static std::string band_receipt(const char* value, std::uint32_t engine_rows) {
        const auto rows = resolve_band(value, engine_rows);
        const bool set = value != nullptr;
        const auto shown = rows == every_width ? std::string("all") : std::to_string(rows);
        const auto width = rows == every_width ? std::string("all") : std::to_string(rows / (depth + 1U));
        return std::string("strix-fixed-depth-band/v1 depth=") + std::to_string(depth) + " band_rows=" + shown +
               " max_width=" + width + " source=" +
               (set ? (rows == every_width ? "env-on" : rows != 0U ? "env-band" : "env-off")
                    : rows != 0U ? "engine" : "none");
    }
    [[nodiscard]] static std::string band_receipt(std::uint32_t band_rows) { return band_receipt(setting(), band_rows); }
    // The depth a fixed round offers: the configured maximum, capped by K and by the structural round limit.
    [[nodiscard]] static constexpr std::uint32_t offer(std::uint32_t max_draft, std::uint32_t structural) noexcept {
        return std::min({max_draft, depth, structural});
    }
    // A fixed round needs a batched drafter, two or more lanes and the ordinary (not wide) route. EXACT keeps its
    // round shape.
    [[nodiscard]] static constexpr bool applies(bool on, bool startup_trial, bool wide_round, bool adaptive,
                                                bool batch_speculate, std::uint32_t width,
                                                bool exact_schedule = false) noexcept {
        return on && !exact_schedule && !startup_trial && !wide_round && adaptive && batch_speculate && width > 1U;
    }
    [[nodiscard]] static std::string receipt(bool on, bool served_block, bool round_proposer) {
        return std::string("strix-fixed-depth/v1 fixed_depth=") + (on ? "on" : "off") +
               " depth=" + std::to_string(on ? depth : 0U) + " cap=structural cost_gate=" + (on ? "bypassed" : "on") +
               " served_block=" + (served_block ? "1" : "0") + " round_proposer=" + (round_proposer ? "1" : "0");
    }
};

struct ServedLanePolicy {
    std::uint32_t max_live = 1U;
    bool served_block = false;
    bool model_only = false;
    bool native_block_round = false;
    bool automatic_block = false;
    bool wide_named_block = false;
    bool exact_schedule = false;
    LaneCostPolicy cost_policy = LaneCostPolicy::legacy;
    bool round_proposer = false;
    // STRIX_SERVE_SCHEDULED_SPECULATION=1 (FAST, default off): admission
    // first, see CohortConfig::admission_first_drafts.
    bool admission_first = false;

    [[nodiscard]] std::uint32_t limit(bool verify_matches_decode, std::uint32_t slots,
                                      std::uint32_t verify_rows = UINT32_MAX) const noexcept {
        if (!verify_matches_decode || verify_rows < 2U) return 1U;
        return round_proposer ? slots : std::min({max_live, slots, verify_rows - 1U});
    }
    [[nodiscard]] bool admits_model_round(std::uint32_t candidate_lanes, std::uint32_t physical_rows,
                                          std::uint32_t logical_rows) const noexcept {
        return candidate_lanes > 1U && (round_proposer ? physical_rows > 1U : logical_rows > candidate_lanes);
    }
};

// Size the verify and tap workspace for the candidate. The scheduler gates
// batched drafting at runtime, while the taps also serve the singleton chain.
[[nodiscard]] inline ServedLanePolicy resolve_served_lane_policy(
    bool hip, const spec::ResolvedDrafter& block, spec::BlockRoutePolicy route, std::uint32_t slots,
    bool wide_enabled, bool exact_schedule, bool sidecar, WideVerifyPlan wide_verify = {}) {
    const bool named = route.legacy_named;
    // FAST and TURBO price either drafter source on one route: the explicit
    // round switch and the wide-cohort workspace protection follow the block
    // route there, not the source (EXACT keeps the named-only contract).
    const bool block_route = named || route.measured_cohort;
    const bool rounds_off = route.measured_cohort && !explicit_block_rounds_requested(true, slots) && slots > 1U;
    const bool automatic = !rounds_off &&
        (route.measured_cohort || (block.enabled() && spec::is_auto_drafter(block.source)));
    const bool explicit_round = explicit_block_rounds_requested(named, slots);
    const bool wide_round = block.enabled() && wide_verify.rows != 0U;
    const bool wide_named = block_route && (wide_cohort_admits(slots, wide_enabled) || wide_round);
    const bool proposer = !exact_schedule && slots > 1U &&
        envcfg::flag("STRIX_SERVE_ROUND_PROPOSER", true, EnvFlagMatch::exact);
    const bool automatic_round = automatic || (proposer && !block_route && sidecar);
    const bool mixed = mixed_rounds_enabled(automatic_round || explicit_round || wide_named || wide_round);
    // Admission first is a hold on a round proposer bound for another
    // reason. It does not change the pricing policy or open the proposer:
    // doing so bought losing drafts at C8 on the named route.
    const bool admission_first = proposer && (automatic_round || explicit_round) &&
        envcfg::flag("STRIX_SERVE_SCHEDULED_SPECULATION", false, EnvFlagMatch::exact);
    auto cost_policy = LaneCostPolicy::legacy;
    if (automatic_round || wide_round) {
        const auto requested = envcfg::number<unsigned>("STRIX_SERVE_LANE_COST_GATE", 1U, 0U, 1U);
        if (requested == 0U) cost_policy = LaneCostPolicy::off;
        else cost_policy = exact_schedule ? LaneCostPolicy::exact : LaneCostPolicy::measured;
    }
    const bool round_proposer = mixed && proposer && (automatic_round || wide_round) &&
        cost_policy == LaneCostPolicy::measured;
    const auto candidate = automatic ? (hip ? 8U : 64U) : slots;
    const auto live = !mixed ? 1U : round_proposer ? slots : std::min(slots, lane_speculation_max_live(candidate));
    return {.max_live = live, .served_block = route.resident, .model_only = route.model_only,
            .native_block_round = live > 1U && (automatic_round || explicit_round || wide_round), .automatic_block = automatic,
            .wide_named_block = wide_named, .exact_schedule = exact_schedule, .cost_policy = cost_policy,
            .round_proposer = round_proposer, .admission_first = admission_first && round_proposer};
}

[[nodiscard]] inline ServedLanePolicy admit_served_lane_policy(ServedLanePolicy policy, const CohortBackend& backend,
                                                               bool verify_matches_decode, bool resident_block) {
    const bool native = backend.device_drafts();
    policy.served_block = policy.served_block && resident_block;
    policy.model_only = policy.model_only && policy.served_block;
    policy.max_live = policy.limit(verify_matches_decode, backend.lanes(),
                                   std::min(backend.max_round_verify_rows(), backend.rows_per_round()));
    if ((policy.automatic_block || policy.round_proposer) && !native) policy.max_live = 1U;
    // EXACT, any drafter source: a mixed round needs verify rows beyond one
    // anchor per lane. Otherwise every round would run the batched verify
    // pass without room for a draft, which the plain decode does cheaper.
    if (policy.exact_schedule && backend.max_round_verify_rows() <= backend.lanes()) policy.max_live = 1U;
    policy.round_proposer = policy.round_proposer && policy.max_live > 1U && backend.proposes_in_round();
    policy.admission_first = policy.admission_first && policy.round_proposer;
    policy.native_block_round = policy.native_block_round && native && policy.max_live > 1U;
    if (FixedServeDepth::requested())
        std::cerr << FixedServeDepth::receipt(true, policy.served_block, policy.round_proposer) << '\n';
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
    ResidentWindowPreparation prepare_window_programs(ResidentKvBudget budget, const Memory& admission,
        ResidentSlotFootprint footprint, Memory& memory, ReadMemory read_memory) {
        if (!decoder_->window_programs()) {
            // The receipt names the first declining admission term (resident_window_policy.hpp).
            const char* reason = "resident route";
            if constexpr (requires(const Decoder& decoder) {
                              { decoder.window_programs_decline() } -> std::same_as<ResidentWindowDecline>;
                          })
                reason = resident_window_decline_name(decoder_->window_programs_decline());
            decoder_->set_window_programs(false);
            return {0U, 0U, reason};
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
            const auto plan = budget.plan(admission.free, admission.total, footprint, 0U, bytes, paged_prefix_budget());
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

    template <class Memory, class ReadMemory>
    void prepare_cohort_programs(ResidentKvBudget budget, std::uint64_t admission_free,
        ResidentSlotFootprint footprint, std::uint64_t window_bytes, Memory& memory, ReadMemory read_memory) {
        if constexpr (requires(Decoder& decoder, const std::function<bool(std::uint64_t)>& charge) {
            decoder.cohort_programs().stable_decode_epilogue;
            { decoder.prewarm_cohort_programs(1U, charge) } -> std::same_as<exec::CohortProgramPreparation>;
        }) {
            if (!decoder_->cohort_programs().stable_decode_epilogue || !startup_cohort_warmup_enabled()) return;
            budget.slots = lanes_;
            const auto fits = [&](std::uint64_t bytes) {
                if (bytes > UINT64_MAX - window_bytes) return false;
                const auto plan = budget.plan(admission_free, memory.total, footprint, 0U,
                                              window_bytes + bytes, paged_prefix_budget());
                return plan.slots == lanes_ && plan.keep_window_programs;
            };
            const auto warmed = measure_startup("cohort_graph_warmup", [&] {
                const exec::RouteCounterScope count(exec::route_counters_enabled() ? &startup_routes_ : nullptr);
                if (live_decode_weight_routes())
                    return exec::CohortProgramPreparation{.decline = "live decode weight routes"};
                return decoder_->prewarm_cohort_programs(lanes_, fits);
            });
            memory = read_memory();
            if (warmed.decline)
                profile::record_decline({"STRIX_SERVE_COHORT_WARMUP", "all-buckets", warmed.count ? "partial" : "lazy",
                    profile::DeclineOrigin::load, "lanes=" + std::to_string(lanes_), warmed.decline}, std::cerr);
            std::cerr << "strix-resident-cohort-prewarm/v1 buckets=";
            if (warmed.count == 0U) std::cerr << '-';
            for (unsigned i = 0U; i < warmed.count; ++i) {
                if (i != 0U) std::cerr << ',';
                std::cerr << warmed.buckets[i];
            }
            std::cerr << " captures=" << warmed.count << " scalar_captures=" << warmed.scalar_captures
                      << " advance_replays=" << warmed.advance_replays << " ms=" << warmed.ms << " bytes=" << warmed.bytes
                      << " mib=" << static_cast<double>(warmed.bytes) / (1024.0 * 1024.0);
            // Wide mixed verify graphs (STRIX_SERVE_WIDE_MIXED_GRAPHS=1): the decoder returns nothing when off.
            if constexpr (requires(Decoder& decoder, const std::function<bool(std::uint64_t)>& charge) {
                { decoder.prewarm_mixed_programs(1U, charge)->buckets };
            }) {
                const auto cohort_bytes = warmed.bytes;
                const auto mixed_fits = [&](std::uint64_t bytes) {
                    return bytes <= UINT64_MAX - cohort_bytes && fits(cohort_bytes + bytes);
                };
                const auto mixed = [&] {
                    const exec::RouteCounterScope count(exec::route_counters_enabled() ? &startup_routes_ : nullptr);
                    return decoder_->prewarm_mixed_programs(lanes_, mixed_fits);
                }();
                if (mixed) {
                    memory = read_memory();
                    std::cerr << " mixed_buckets=";
                    if (mixed->buckets.empty()) std::cerr << '-';
                    for (std::size_t i = 0U; i < mixed->buckets.size(); ++i)
                        std::cerr << (i != 0U ? "," : "") << mixed->buckets[i];
                    std::cerr << " mixed_captures=" << mixed->captures << " mixed_ms=" << mixed->ms
                              << " mixed_reason=" << mixed->reason;
                }
            }
            std::cerr << '\n';
        }
    }

    FixedKvCohort(std::unique_ptr<Decoder> decoder, std::uint32_t context,
                  std::uint32_t rows, std::uint32_t lanes, PrefillPolicy policy = {}, std::uint32_t round_rows = 0U)
        : decoder_(std::move(decoder)), context_(context), rows_(rows), lanes_(lanes),
          round_rows_(round_rows == 0U ? rows : round_rows), prefill_policy_(std::move(policy)),
          generations_(lanes), active_slots_(lanes) {
        if (!decoder_ || context_ == 0U || lanes_ == 0U || rows_ == 0U || lanes_ > round_rows_ || round_rows_ < rows_)
            throw std::invalid_argument("invalid fixed KV cohort geometry");
        if constexpr (kStepped) stepped_.resize(lanes_);
        if constexpr (kSelectsRoute) emits_first_ = decoder_->prefill_emits_first();
        if constexpr (kPrefillArena) {
            auto* resident = decoder_.get();
            prefill_arena_ = std::make_unique<session::PrefillArena>(resident->prefill_scratch_capacity(), lanes_,
                [resident] { return resident->prefill_scratch_ready(); });
        }
        window_.reserve(lanes_);
        if constexpr (requires(Decoder& d) { d.configure_served_slots(std::uint32_t{}); })
            decoder_->configure_served_slots(lanes_);
        else decoder_->allocate_slots(lanes_);
    }

    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t rows_per_round() const override { return round_rows_; }
    bool aborts_verify_lanes() const override { return true; }
    // The resident decoders plan attention from attn::DecodeRequestShape (context_band in the graph key): a decoder
    // that does not say otherwise is treated as band-planned, which only narrows the lagged stretch.
    [[nodiscard]] bool plans_by_context_band() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.plans_by_context_band(); })
            return decoder_->plans_by_context_band();
        return true;
    }
    std::uint32_t max_positions() const override { return context_; }

    [[nodiscard]] bool prefill_emits_first() const override { return emits_first_; }
    [[nodiscard]] bool lazy_resident_lanes() const override {
        if constexpr (requires(const Decoder& d) { d.lazy_served_slots(); }) return decoder_->lazy_served_slots();
        return false;
    }
    std::uint32_t grow_lanes(std::span<const std::uint32_t> free_lanes, std::uint32_t queued) override {
        if constexpr (requires(Decoder& d, std::span<const std::uint32_t> ids, std::uint32_t n) {
                          d.grow_served_slots(ids, n); })
            return decoder_->grow_served_slots(free_lanes, queued);
        return 0U;
    }
    void prepare_lane(std::uint32_t lane) override {
        if constexpr (requires(Decoder& d, std::uint32_t n) { d.prepare_served_slot(n); })
            decoder_->prepare_served_slot(lane);
    }
    [[nodiscard]] bool lane_backed(std::uint32_t lane) const override {
        if constexpr (requires(const Decoder& d) { d.served_slot_backed(lane); }) return decoder_->served_slot_backed(lane);
        else return false;
    }
    [[nodiscard]] bool prefer_backed_lanes() const override {
        if constexpr (requires(const Decoder& d) { d.lazy_defer(); }) return decoder_->lazy_defer();
        else return false;
    }
    [[nodiscard]] bool lane_pending(std::uint32_t lane) override {
        if constexpr (requires(Decoder& d) { d.lane_pending(lane); }) return decoder_->lane_pending(lane);
        else return false;
    }
    std::uint32_t settle_background_lanes() override {
        if constexpr (requires(Decoder& d) { d.settle_backfilled_slots(); }) {
            if (!staged_) return decoder_->settle_backfilled_slots();
        }
        return 0U;
    }
    void backfill_lanes(std::uint32_t live) override {
        if constexpr (requires(Decoder& d, std::uint32_t n) { d.backfill_served_slots(n); }) {
            if (!staged_) decoder_->backfill_served_slots(live);
        }
    }
    [[nodiscard]] std::string run_window_receipt() override {
        return lanes_binding_ ? lanes_binding_->run_window_receipt() : std::string{};
    }
    // Idle release (lazy decoders): the decoder lists lanes idle for its hold; a lane live here or still waiting for
    // a deferred release is never returned. The lane's drafter context goes with its decoder slot, in one batch.
    std::uint32_t release_idle_lanes(std::chrono::steady_clock::time_point now) override {
        if constexpr (requires(Decoder& d, const Decoder& v, std::span<const std::uint32_t> ids) {
                          v.due_idle_slots(now); d.evict_idle_slots(ids); }) {
            if (staged_) return 0U;
            // Under load the decoder's loaded hold applies (equal to the idle hold unless deferred growth is on).
            const bool loaded = std::ranges::any_of(generations_, [](const auto& g) { return g.live; });
            auto due = decoder_->due_idle_slots(now, loaded);
            std::erase_if(due, [&](std::uint32_t lane) {
                return lane >= lanes_ || generations_.at(lane).live ||
                    std::ranges::find(pending_releases_, lane) != pending_releases_.end();
            });
            if (due.empty()) return 0U;
            discard_decode_advance();
            if (lanes_binding_)
                for (const auto lane : due) lanes_binding_->release_round_draft_lane(lane);
            return decoder_->evict_idle_slots(due, loaded);
        }
        return 0U;
    }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_idle_release() const override {
        if constexpr (requires(const Decoder& d) { d.next_idle_release(); }) return decoder_->next_idle_release();
        return std::nullopt;
    }
    void report_lane_memory(const char* phase) override {
        if constexpr (requires(const Decoder& d) { d.report_lazy_memory(phase); }) decoder_->report_lazy_memory(phase);
    }
    std::uint32_t settle_startup_lanes() override {
        if constexpr (requires(Decoder& d) { d.evict_startup_slots(); }) {
            // The calibration bound drafter contexts at first grant on the lanes it grew: return them with the
            // decoder slots, so a cold start keeps what a warm start keeps (slot 0 and its context only).
            if constexpr (requires(const Decoder& d, unsigned n) { d.startup_slot_evictable(n); }) {
                if (lanes_binding_) {
                    bool discarded = false;
                    for (std::uint32_t lane = 1U; lane < lanes_; ++lane) {
                        if (!decoder_->startup_slot_evictable(lane)) continue;
                        if (!discarded) discard_decode_advance();
                        discarded = true;
                        lanes_binding_->release_round_draft_lane(lane);
                    }
                }
            }
            return decoder_->evict_startup_slots();
        }
        return 0U;
    }

    void bind_request_weights(RequestWeightPolicy policy, bool live_decode = false, bool by_width = false) {
        fixed_weight_route_ = nullptr;
        request_weight_policy_ = std::move(policy);
        live_decode_weights_ = live_decode;
        live_decode_weight_widths_ = by_width;
    }
    // The string describes the image already bound to this instance.
    void bind_fixed_request_weights(const char* route) {
        bind_request_weights({});
        fixed_weight_route_ = route;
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
        if (!request_weight_policy_) return fixed_weight_route_;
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
        if constexpr (kEmbedRows) {
            if (lane < lane_embeds_.size() && lane_embeds_[lane]) {
                const auto run = session::resolve_embed_run(tokens, lane_embeds_[lane],
                                                            session::EmbedResolveRules{Decoder::embed_width()});
                prefill_top_ = decoder_->prefill_slot_spliced(lane, run.tokens, first, scope.final, run.splice);
                if (lease) lease->complete();
                // Supplied rows now live in KV. Keep the table through every prompt piece, but do not
                // let a completed image prefix disable text decode or other lanes' prompt routes.
                if (scope.final) lane_embeds_[lane].reset();
                if (emits_first_ && scope.final) prefill_lane_ = lane;
                return;
            }
        }
        if constexpr (kEmitsFirst) {
            if (emits_first_) {
                // The window is now this lane's prefill at row 0.
                bool publishes_scores = true;
                if constexpr (kStepped) {
                    // bounded pieces stepped over the decoder's whole-prompt task (strix/serve/stepped_prompt.hpp)
                    const auto id = stepped_.call(*decoder_, lane, tokens, first, scope);
                    publishes_scores = id.has_value();
                    if (id) prefill_top_ = *id;
                } else if constexpr (requires { decoder_->prefill_slot_piece(lane, tokens, first, scope.final); }) {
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
        if (has_embed_lanes()) return PrefillGroupCapacity::refused("embedding-rows-solo-prefill");
        if constexpr (kStepped) {
            // one resumable prefill task per engine: a group never runs while a lane's prompt task is open
            if (emits_first_ && stepped_.any_open()) return PrefillGroupCapacity::refused("stepped-prompt-open");
        }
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
        if constexpr (requires { decoder_->prefill_group_refusal(); })
            return PrefillGroupCapacity::refused(decoder_->prefill_group_refusal());
        return CohortBackend::prompt_group_capacity();
    }
    [[nodiscard]] bool prompt_steps() const override {
        if constexpr (kStepped) return emits_first_;
        else return false;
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
        if (has_embed_lanes()) {
            throw std::invalid_argument("fixed KV cohort: embedding rows require independent prompt pieces");
        }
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
        if constexpr (kPackedPromptPieces || kGenericPhases)
            if (const auto* reply = phase_prompt_reply(lane)) return reply->top;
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
        // a stepped task runs whole units of its own plan: every cut keeps the bits
        if constexpr (kStepped) {
            if (emits_first_) return PromptPieceRule{1U, 0U};
        }
        if constexpr (kPieces) return decoder_->prefill_piece_rule();
        else return {};
    }
    std::uint64_t prompt_call_chunk(std::uint64_t rows) const override {
        if constexpr (kStepped) {
            if (emits_first_) return rows;
        }
        if constexpr (kPieces) return decoder_->prefill_call_chunk_rows(rows);
        else return rows;
    }

    // Generic phase programs (PhaseProgram) for a decoder that declares no co-forward trait of its own: each piece
    // on prefill_request, the decode rows on verify (verify_phase_programs, lone pieces). The engine sets the bounds.
    void set_phase_program(PhaseProgram program) { phase_ = program; }  // ignored when the decoder has the trait
    [[nodiscard]] PhaseProgram phase_program() const override { return phase_; }

    [[nodiscard]] ForwardPromptRows forward_prompt_rows() const override {
        if (has_embed_lanes()) return {};
        if constexpr (kCoForward) {
            if (emits_first_ && lanes_ > 1U) return decoder_->co_forward_limits();
        } else {
            if (lanes_ > 1U) return phase_program_rows(phase_, rows_per_forward());
        }
        return {};
    }

    [[nodiscard]] bool co_forward_prompt_eligible(const CohortPrefillScope& scope) const override {
        if (has_embed_lanes()) return false;
        if constexpr (kCoForward) return decoder_->co_forward_prompt_eligible(scope);
        return phase_.enabled;
    }

    [[nodiscard]] std::size_t packable_prompt_prefix(std::span<const CohortPrompt> members) const override {
        if (has_embed_lanes()) return 0U;
        if constexpr (kPackedPromptPieces)
            return phase_prompt_prefix(members, prompt_group_capacity().single_pass());
        return 0U;
    }

    void prefill_packed_prompts(std::span<const CohortPrompt> members) override {
        if constexpr (kPackedPromptPieces) {
            if (members.size() < 2U || packable_prompt_prefix(members) != members.size())
                throw std::invalid_argument("fixed KV cohort: invalid packed prompt pass");
            const auto capacity = prompt_group_capacity().single_pass();
            const auto rows = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(capacity.rows, std::numeric_limits<std::uint32_t>::max()));
            verify_phase_programs(members, {}, {}, {}, {.rows = rows, .co_forward_rows = rows});
        } else {
            CohortBackend::prefill_packed_prompts(members);
        }
    }

    [[nodiscard]] bool admits_staged_programs(std::span<const CohortPrompt> prompts,
                                               std::span<const CohortGroup> groups, std::size_t rows) const override {
        if constexpr (kStageMixedForward && requires(const Decoder& decoder) {
            decoder.admits_staged_programs(prompts, groups, rows);
        }) return decoder_->admits_staged_programs(prompts, groups, rows);
        return false;
    }

    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        if constexpr (kPhasePrograms || kGenericPhases) {
            const auto limits = forward_prompt_rows();
            if (limits.phase_programs && !prompts.empty() && !admits_staged_programs(prompts, groups, tokens.size())) {
                verify_phase_programs(prompts, groups, tokens, top, limits);
                return;
            }
        }
        if constexpr (kStageMixedForward || kLegacyCoForward) {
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
                        co_forward_members_.push_back({group.lane, tokens.subspan(offset, group.rows), group.rows, false,
                            group.rows == 1U ? ForwardRowRole::decode : ForwardRowRole::verify,
                            group.reads_scores, group.prompt_window, group.live_lanes});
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
                const bool decode_first = kStageMixedForward || limits.decode_first || staged;
                if (decode_first) append_decode();
                for (const auto& member : prompts)
                    co_forward_members_.push_back({member.lane, member.tokens, member.final ? 1U : 0U, member.first,
                        ForwardRowRole::prompt, member.reads_scores, false, 0U, member.prompt_rows, member.positions});
                if (!decode_first) append_decode();

                co_forward_top_.resize(scores);
                auto lease = limits.phase_programs ? lease_co_forward(prompt_rows) :
                                                     lease_co_forward(prompt_rows + tokens.size());
                try {
                    const auto staged_members = staged ? groups.size() : 0U;
                    if constexpr (kStageMixedForward) {
                        // The backend owns the KV transaction until this call returns. On failure it must unwind
                        // any new window or prompt state before the cohort withdraws the unpublished replies.
                        const MixedForwardBatch batch(co_forward_members_, limits.co_forward_rows, scores, staged_members);
                        if constexpr (std::same_as<decltype(decoder_->forward_slots_mixed(batch, co_forward_top_)), bool>) {
                            if (!decoder_->forward_slots_mixed(batch, co_forward_top_)) {
                                if constexpr (kPhasePrograms || kGenericPhases) {
                                    if (limits.phase_programs) {
                                        if (lease) lease->complete();
                                        lease.reset();
                                        verify_phase_programs(prompts, groups, tokens, top, limits);
                                        return;
                                    }
                                }
                                throw std::runtime_error("fixed KV cohort: staged program declined without a fallback");
                            }
                        } else decoder_->forward_slots_mixed(batch, co_forward_top_);
                    } else {
                        decoder_->forward_slots_with_prompts(co_forward_members_, co_forward_top_, staged_members);
                    }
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
        if constexpr (requires(Decoder& d) { d.set_verify_live_lanes(std::uint32_t{}); })
            decoder_->set_verify_live_lanes(groups.empty() ? 0U : groups.front().live_lanes);
        if constexpr (kMixed) {
            // A lone window (one group) keeps the decoder's window path when it has one (its window programs); any
            // verify of several lanes with a window takes the mixed pass.
            bool mixed = kStageWholeRound;  // a variable, not a constant condition (MSVC C4127 under /WX)
            if constexpr (!kStageWholeRound) {
                const bool lone_window = kWindows && groups.size() == 1U;
                mixed = !lone_window && std::ranges::any_of(groups, [](const CohortGroup& g) { return g.rows != 1U; });
                // A prompt window always takes the mixed pass (its route never depends on the lanes beside it).
                mixed = mixed || std::ranges::any_of(groups, &CohortGroup::prompt_window);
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
                if constexpr (kDecodeScoreReaderSet) decode_score_readers_.push_back(group.reads_scores);
                else reads_scores = reads_scores || group.reads_scores;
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
            // Device-resolved lag: round N stays unread while N+1 is planned (its start is resolved on the device).
            if constexpr (kDeviceLag)
                if (!(resolving_lag() && staged_ && !lag_stage_ && lagged_round_admits(lanes))) settle_device_lag();
            const bool admitted = (!staged_ || lagged_round_admits(lanes)) && lanes_binding_ &&
                                  decoder_->admits_resident_round_inputs(stop_ids) &&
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
                std::ranges::any_of(groups, [&](const CohortGroup& group) {
                    return group.reads_scores && (group.rows != 1U || wide_verify_plan().rows == 0U ||
                                                 !supports_final_logits());
                }))
                throw std::invalid_argument("fixed KV cohort: invalid resident greedy round");
            require_prefill_idle();
            if (can_stage_lagged()) {
                // Round N stays staged as the ring head; round N+1 goes to each lane's lag slot. Checked before N
                // moves: a refused or invalid round N+1 leaves N pending and committable.
                if (!lagged_groups_match(groups))
                    throw std::logic_error("fixed KV cohort: lagged round does not match the pending round");
                validate_decode_groups(groups, tokens, top);
                stage_lagged_over_head(groups);
                stage_lagged_ = true;
                try {
                    verify_mixed(groups, tokens, top, stops, keep, usable);
                } catch (...) {
                    stage_lagged_ = false;
                    throw;
                }
                stage_lagged_ = false;
                return;
            }
            if (spec_lagged_commit_enabled() && staged_ && verify_pending_)
                throw std::logic_error("fixed KV cohort: resident round over an uncommitted round");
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
        if (lane < lane_embeds_.size() && lane_embeds_[lane]) return 1U;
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

    // Prompt windows: a decoder that starts a fresh sequence without rows serves prompts as kept windows of its
    // mixed verify (the same pass, so a window's bits are its lone window's). A lane that holds supplied embedding
    // rows declines for itself only (its max_window is one row, so the scheduler never routes it to windows); the
    // text lanes admitted beside it keep the window route they were certified for.
    [[nodiscard]] bool supports_prompt_windows() const override {
        if constexpr (kPromptWindows) return max_batch_verify_rows() >= 2U;
        else return false;
    }

    [[nodiscard]] bool begin_prompt_window(std::uint32_t lane) override {
        if (lane < lane_embeds_.size() && lane_embeds_[lane]) return false;
        if constexpr (kPromptWindows) {
            if (lane >= lanes_) return false;
            discard_staged();  // before any backend work, as prefill does
            if (lane < generations_.size()) generations_[lane] = {};
            withdraw();
            decoder_->begin_prompt_window(lane);
            return true;
        } else {
            return false;
        }
    }

    [[nodiscard]] std::uint32_t max_round_verify_rows() const override {
        if constexpr (kMixed && requires(const Decoder& decoder) { decoder.max_mixed_round_rows(); })
            return std::min(round_rows_, decoder_->max_mixed_round_rows());
        return CohortBackend::max_round_verify_rows();
    }

    [[nodiscard]] WideVerifyPlan wide_verify_plan() const override {
        if constexpr (kMixed && requires(const Decoder& decoder) { decoder.wide_verify_plan(); })
            return lanes_binding_ && lanes() > 1U && !live_decode_weight_routes() ? decoder_->wide_verify_plan()
                                                                                  : WideVerifyPlan{};
        return {};
    }

    void finish_wide_verify_calibration() override {
        if constexpr (kMixed && requires(Decoder& decoder) { decoder.wide_verify_plan(); decoder.synchronize(); })
            decoder_->synchronize();
    }

    [[nodiscard]] std::uint32_t limit_verify_rows(std::uint32_t live, std::uint32_t offered) const override {
        if constexpr (kMixed && requires(const Decoder& decoder) { decoder.limit_verify_rows(live, offered); })
            return decoder_->limit_verify_rows(live, offered);
        return offered;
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

    [[nodiscard]] PromptLeafPlan prompt_leaf_plan() const override {
        if constexpr (kReadsLogits) {
            // The slot and paged capture contracts own the complete prompt
            // state. An external draft binding may own additional live taps.
            if (emits_first_ && !lanes_binding_ && !device_drafts() && supports_final_logits() &&
                (lane_state_supported() || paged_prefix_budget() != 0U))
                return {1U, static_cast<std::uint32_t>(decoder_->logit_width())};
        }
        return {};
    }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        if constexpr (kReadsLogits) {
            if constexpr (kPackedPromptPieces || kGenericPhases)
                if (const auto* reply = phase_prompt_reply(lane); reply && !reply->logits.empty()) return reply->logits;
            return read_row(lane, final_row(lane));
        } else {
            return CohortBackend::read_final_logits(lane);
        }
    }

    void commit(std::span<const std::uint32_t> keep) override { finish_verify(keep, false); }
    void commit_or_abort(std::span<const std::uint32_t> keep) override { finish_verify(keep, true); }
    void discard_verify() override {
        if constexpr (kDeviceLag) {
            lag_stage_.reset();
            decoder_->discard_deferred_reply();
            lag_replies_ = 0U;
        }
        before_work();
    }

    // Device-resolved lag start (kResolvedLag and the decoder's run-time resolves_lag_start()): see CohortBackend.
    [[nodiscard]] bool resolves_lag_start() const override { return lags_resident_greedy() && resolving_lag(); }
    [[nodiscard]] std::span<const std::uint32_t> resident_round_inputs(const ResidentTicket& ticket) const override {
        for (const auto& entry : lag_inputs_)
            if (entry.id == ticket.slot && entry.resolved) return entry.tokens;
        return {};
    }

    // STRIX_SPEC_LAGGED_COMMIT on a decoder with device lag (kDeviceLag: the CUDA resident decoder): round N+1 is
    // submitted over the staged, read, uncommitted round N and its reply is collected later. Exact by construction:
    // - N+1 lags (lag slot, reply deferred) only when the drafter's reconciled ring covers every window and each
    //   starts at its head's full-acceptance frontier; the window rows are the ring's (bonus + chained drafts).
    // - Otherwise (a partial keep in N, no ring entry, a refused lag shape) N+1 is a sync block: it is staged after
    //   N commits, at the committed frontier, with the ring's rows or, without them, N's bonus as anchor.
    // - A decoder with device-resolved starts (kResolvedLag) takes N+1 before N is read, whatever N's device keep:
    //   N+1's rows are placeholders, its start and inputs are resolved on the device from keep_N, and the resolved
    //   inputs are read with its reply. No sync block, no repair pass.
    [[nodiscard]] bool lags_resident_greedy() const override {
        if constexpr (kDeviceLag) return spec_lagged_commit_enabled() && decoder_->lags_resident_rounds();
        return false;
    }

    ResidentTicket submit_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                          std::span<std::uint32_t> top,
                                          std::span<const std::span<const std::uint32_t>> stops,
                                          std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
        if constexpr (kDeviceLag) {
            if (lags_resident_greedy()) return submit_device_lag(groups, tokens, top, stops, keep, usable);
        }
        return CohortBackend::submit_resident_greedy(groups, tokens, top, stops, keep, usable);
    }

    void collect_resident_greedy(ResidentTicket& ticket) override {
        if constexpr (kDeviceLag) {
            if (!ticket.collected) {
                if (lag_stage_ && lag_stage_->id == ticket.slot) realize_lag_stage();
                else
                    while (reply_queued(ticket.slot)) collect_lag_reply();  // oldest first
                ticket.waited = lag_waited(ticket.slot);
                ticket.collected = true;
                return;
            }
        }
        ticket.collected = true;
    }

    // True for a decoder whose resident rounds lag on the device (the CUDA resident decoder; HIP keeps false at run
    // time through lags_resident_rounds()).
    [[nodiscard]] static constexpr bool device_lag_capable() noexcept { return kDeviceLag; }

    // Counters of the device lag (tests, receipts): rounds submitted lagged (resolved: device-resolved start), sync
    // blocks, blocked reply reads.
    struct DeviceLagCounters {
        std::uint64_t lagged = 0U, sync_blocks = 0U, deferred = 0U, blocked = 0U, reads = 0U, resolved = 0U;
    };
    [[nodiscard]] const DeviceLagCounters& device_lag_counters() const noexcept { return lag_counters_; }
    // Lagged commit: a keep-0 abort of round N+1 while round N is still staged (N stays pending for its commit).
    [[nodiscard]] bool lagged_round_staged() const noexcept { return lag_head_.has_value(); }
    void abort_lagged() {
        if constexpr (kLaggedStage) {
            if (!lag_head_) throw std::logic_error("fixed KV cohort: no lagged round to abort");
            require_prefill_idle();
            if (mixed_staged_) decoder_->abort_lagged_slot_rows(std::span<const SlotRows>(mixed_lanes_));
            mixed_staged_ = false;
            restore_lag_head();
        } else {
            throw std::logic_error("fixed KV cohort: no lagged round to abort");
        }
    }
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
        if constexpr (kLaggedStage) {
            if (lag_head_) {
                commit_lag_head(keep, allow_abort);
                return;
            }
        }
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
                        commit_mixed_lanes();
                    }
                } else {
                    commit_mixed_lanes();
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
    void bind_lanes(std::unique_ptr<FixedKvLaneBinding> binding) {
        if (binding) binding->set_resident_lane_count(lanes_);
        lanes_binding_ = std::move(binding);
    }
    // Called once on the selected service (not on load candidates): the slots'
    // draft state is budgeted per slot, so the first wide batch admits without
    // allocating it.
    void prepare_round_drafts() {
        if constexpr (requires(const Decoder& d) { d.lazy_served_slots(); })
            if (decoder_->lazy_served_slots()) return;
        if (lanes_ < 2U || !lanes_binding_ || !lanes_binding_->proposes_in_round()) return;
        measure_startup("round_draft_reserve", [&] { lanes_binding_->prepare_round_drafts(lanes_); });
    }
    void report_resident_memory() const {
        if constexpr (requires(const Decoder& d) { d.report_slot_memory("startup"); })
            decoder_->report_slot_memory("startup");
        if (lanes_binding_) lanes_binding_->report_round_draft_memory("startup");
    }
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        if (!lanes_binding_) return nullptr;
        require_prefill_idle();
        discard_decode_advance();
        return lanes_binding_->chain_drafter(lane, anchor, position);
    }
    void lane_observe_stream(std::uint32_t lane, std::span<const std::uint32_t> stream) override {
        if (lanes_binding_) lanes_binding_->observe_stream(lane, stream);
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
        if (lane < lane_embeds_.size() && lane_embeds_[lane]) return false;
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
    [[nodiscard]] std::optional<spec::RoundDeviceTimes> resident_round_device_times() const override {
        return lanes_binding_ ? lanes_binding_->resident_round_device_times() : std::nullopt;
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
        if constexpr (kStepped) stepped_.release(*decoder_, lane);  // an open prompt task stops at its unit boundary
        if (lane == prefill_lane_) prefill_lane_ = kNoLane;
        std::ranges::replace(group_lanes_, lane, kNoLane);
        if constexpr (kPackedPromptPieces || kGenericPhases)
            std::erase_if(phase_prompt_replies_, [lane](const auto& reply) { return reply.lane == lane; });
        std::ranges::replace(window_, lane, kNoLane);
        for (auto& w : windows_)
            if (w.lane == lane) w.lane = kNoLane;
        if constexpr (kReleases) {
            if (staged_) pending_releases_.push_back(lane);  // released once the stage is resolved
            else release_slot(lane);
        }
        if (lane < lane_embeds_.size()) lane_embeds_[lane].reset();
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
    [[nodiscard]] bool chains_resident_round(std::span<const session::SlotRows> windows) const override {
        return !kProposes && lanes_binding_ && lanes_binding_->chains_resident_round(windows);
    }
    [[nodiscard]] bool proposes_in_round() const override {
        if constexpr (kRoundProposes && requires(const Decoder& view) { { view.proposes_in_round() } -> std::convertible_to<bool>; })
            return std::as_const(*decoder_).proposes_in_round();
        else if constexpr (kRoundProposes) return true;
        else return !kProposes && lanes_binding_ && lanes_binding_->proposes_in_round();
    }
    void admit_round_draft_lane(std::uint32_t lane) override {
        if (!lanes_binding_ || !lanes_binding_->proposes_in_round()) return;
        before_work();
        lanes_binding_->admit_round_draft_lane(lane);
    }
    [[nodiscard]] bool wide_draft_eligible(std::uint64_t position) const override {
        return !lanes_binding_ || lanes_binding_->wide_draft_eligible(position);
    }
    [[nodiscard]] bool round_draft_ready(std::uint32_t lane, std::uint64_t position) const override {
        return !lanes_binding_ || !lanes_binding_->proposes_in_round() || lanes_binding_->round_draft_ready(lane, position);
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

    bool supports_lane_fork() const override {
        if constexpr (kForks) {
            if constexpr (requires(const Decoder& decoder) { { decoder.supports_fork_slot() } -> std::convertible_to<bool>; })
                return decoder_->supports_fork_slot();
            else return true;
        } else if constexpr (kPagedPrefix) {
            if constexpr (requires(const Decoder& decoder) { decoder.paged_kv_block_rows(); })
                return decoder_->paged_kv_block_rows() != 0U;
            else return true;
        } else if constexpr (kLaneState) {
            return decoder_->slot_state_supported();
        } else {
            return false;
        }
    }
    bool fork_slot(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
        return fork_lane_from(src, dst, rows);
    }
    bool fork_lane_from(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) override {
        if (src == dst || src >= lanes_ || dst >= lanes_ || rows == 0U || rows >= context_) return false;
        if constexpr (kForks) {
            if (!supports_lane_fork()) return false;
            before_work();
            if (!decoder_->fork_slot(src, dst, rows)) return false;
            if (dst < generations_.size()) generations_[dst] = {};
            return true;
        } else if constexpr (kPagedPrefix) {
            if (!supports_lane_fork()) return false;
            before_work();
            auto image = decoder_->capture_slot_prefix(src, rows);
            if (!image) return false;
            if (!decoder_->restore_slot_prefix(dst, rows, *image)) return false;
            if (dst < generations_.size()) generations_[dst] = {};
            return true;
        } else if constexpr (kLaneState) {
            if (!decoder_->slot_state_supported()) return false;
            before_work();
            session::RankState state;
            try {
                state = decoder_->capture_slot_state(src, rows, LaneStatePurpose::prompt);
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const DeviceAllocationError&) {
                throw;
            } catch (const std::exception&) {
                return false;
            }
            if (!state.owner) return false;
            if (!decoder_->restore_slot_state(dst, state, rows)) return false;
            if (dst < generations_.size()) generations_[dst] = {};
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
    [[nodiscard]] bool may_restore_prefix() const override { return kRetains; }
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
    [[nodiscard]] bool lane_state_files_async_safe() const override {
        return lane_state_files();
    }
    void save_lane_state(const session::RankState& state, const std::string& file) override {
        if constexpr (kLaneFiles) {
            const auto bytes = decoder_->encode_slot_state(state);
            lane_state_file::write(file, decoder_->slot_state_layout(), bytes);
        } else {
            CohortBackend::save_lane_state(state, file);
        }
    }
    [[nodiscard]] std::optional<std::vector<LaneStateFileDigest>> save_lane_state_digested(
        const session::RankState& state, const std::string& file) override {
        if constexpr (kLaneFiles) {
            const auto bytes = decoder_->encode_slot_state(state);
            const auto d = lane_state_file::write_digested(file, decoder_->slot_state_layout(), bytes);
            return std::vector<LaneStateFileDigest>{{file, d.bytes, d.fnv}};
        } else {
            return CohortBackend::save_lane_state_digested(state, file);
        }
    }
    [[nodiscard]] session::RankState load_lane_state(const std::string& file) override {
        if constexpr (kLaneFiles) return decoder_->decode_slot_state(lane_state_file::read(file, decoder_->slot_state_layout()));
        else return CohortBackend::load_lane_state(file);
    }
    [[nodiscard]] bool load_lane_state_verified(
        const std::string& file, std::span<const LaneStateFileDigest> expected,
        session::RankState& out) override {
        if constexpr (kLaneFiles) {
            if (expected.size() == 1U && expected.front().path == file) {
                out = decoder_->decode_slot_state(lane_state_file::read_verified(
                    file, decoder_->slot_state_layout(), expected.front().bytes, expected.front().fnv));
                return true;
            }
            return false;
        } else {
            return CohortBackend::load_lane_state_verified(file, expected, out);
        }
    }
    [[nodiscard]] std::uint64_t lane_prefill_rows(const session::RankState& state) const override {
        if constexpr (requires(const Decoder& d) { { d.slot_prefill_rows(state) } -> std::same_as<std::uint64_t>; })
            return std::as_const(*decoder_).slot_prefill_rows(state);
        else return CohortBackend::lane_prefill_rows(state);
    }
    [[nodiscard]] std::string_view lane_prefill_variant(std::uint32_t lane) const override {
        if constexpr (requires(const Decoder& d) { d.prefill_variant(lane); })
            return decoder_->prefill_variant(lane);
        return {};
    }
    [[nodiscard]] std::uint64_t lane_restore_alignment() const override {
        if constexpr (requires(const Decoder& d) { { d.restore_alignment() } -> std::convertible_to<std::uint64_t>; })
            return decoder_->restore_alignment();
        else return CohortBackend::lane_restore_alignment();
    }
    [[nodiscard]] std::uint64_t lane_reuse_limit(std::uint32_t lane) const override {
        if constexpr (requires(const Decoder& d) { d.lane_reuse_limit(lane); })
            return decoder_->lane_reuse_limit(lane);
        return CohortBackend::lane_reuse_limit(lane);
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
                if (co_forward_scores_) return read_row(lane, *co_forward_scores_ + window->offset + row);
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
    // A sampled window's rows in one decoder call (CohortBackend::sample_window): the rows sample_row(lane, 0..n-1)
    // would decide, uncounted. Offered by a decoder with samples_slot_windows() / sample_slot_window(slot, sampler,
    // first, picks) for a device policy on a staged window whose rows it serves itself; false otherwise (the caller
    // then decides row by row).
    bool sample_window(std::uint32_t lane, TokenSampler& sampler, std::uint64_t first,
                       std::span<std::uint32_t> picks) override {
        if constexpr (kWindowSamples && requires(const Decoder& view) {
                          { view.samples_slot_windows() } -> std::convertible_to<bool>;
                          { decoder_->sample_slot_window(std::uint32_t{}, sampler, first, picks) } -> std::convertible_to<bool>;
                      }) {
            if (picks.empty() || !decoder_->samples_slot_windows() || !samples_policy_on_device(sampler.policy())) return false;
            const auto window = std::ranges::find(windows_, lane, &Window::lane);
            if (window == windows_.end() || picks.size() > window->rows || !window->reads_scores) return false;
            if constexpr (kSamples) {
                if (co_forward_scores_) return false;  // those rows are score rows of the co-forward: sample_row serves them
            }
            require_prefill_idle();
            return decoder_->sample_slot_window(window->slot, sampler, first, picks);
        }
        return CohortBackend::sample_window(lane, sampler, first, picks);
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

    [[nodiscard]] bool supports_embed_rows() const override { return kEmbedRows; }
    void bind_lane_embeds(std::uint32_t lane, std::shared_ptr<const session::EmbedTable> table) override {
        if constexpr (kEmbedRows) {
            if (lane >= lanes_) throw std::invalid_argument("fixed KV cohort: invalid embedding lane");
            if (lane_embeds_.empty()) lane_embeds_.resize(lanes_);
            lane_embeds_[lane] = std::move(table);
        } else {
            CohortBackend::bind_lane_embeds(lane, std::move(table));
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
    static constexpr bool kDecodeScoreReaderSet = requires(Decoder& decoder, std::span<const std::uint32_t> slots,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, std::span<const std::uint8_t> readers) {
        decoder.decode_slots_with_score_readers(slots, tokens, top, readers);
    };
    static constexpr bool kMixedScoreReaderSet = requires(Decoder& decoder, std::span<const SlotRows> slots,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, std::span<const std::uint8_t> readers,
        std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep) {
        decoder.stage_slot_rows_with_score_readers(slots, tokens, top, readers, stops, keep);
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
    // Lagged speculative commit (STRIX_SPEC_LAGGED_COMMIT, EXACT, default off): a decoder whose slots keep a depth-2
    // ring of staged windows (session::RowAppendState append(..., lag = true)) stages resident round N+1 on the lag slot
    // over the uncommitted round N. Committing N through commit_slot_rows promotes a lane's lagged window when the lane
    // keeps all of N's rows, and otherwise restores it before N's prefix is committed; abort_lagged_slot_rows rolls the
    // lagged windows back (keep 0) while N stays staged.
    static constexpr bool kLaggedStage = kMixed &&
        requires(Decoder& decoder, std::span<const SlotRows> lanes, std::span<std::uint32_t> ids,
                 std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                 std::span<std::uint32_t> keep) {
            decoder.stage_resident_slot_rows(lanes, ids, top, stops, keep, keep, bool{});
            decoder.abort_lagged_slot_rows(lanes);
        };
    // Device-positioned lag: N+1 logically starts at committed + keep_N. The decoder repairs (re-runs at that
    // frontier, bitwise equal to the synchronous stage there) the lagged window of a lane whose head keeps fewer rows
    // than staged, and reports per slot whether a window is still staged after the head's commit.
    static constexpr bool kPositionedLag = kLaggedStage &&
        requires(const Decoder& decoder) { { decoder.slot_lag_kept(std::uint32_t{}) } -> std::convertible_to<bool>; };
    // Device lag: the decoder defers a resident round's reply and seeds a lagged round from its drafter's ring.
    static constexpr bool kDeviceLag = kPositionedLag &&
        requires(Decoder& decoder, std::span<const SlotRows> lanes, std::span<std::uint32_t> tokens, bool& at) {
            { decoder.lags_resident_rounds() } -> std::convertible_to<bool>;
            decoder.defer_resident_reply(true);
            { decoder.deferred_reply_pending() } -> std::convertible_to<bool>;
            { decoder.collect_deferred_reply() } -> std::convertible_to<bool>;
            decoder.discard_deferred_reply();
            { decoder.lagged_ring_inputs(lanes, tokens, at) } -> std::convertible_to<bool>;
        };
    // Device-resolved lag start: the decoder contract the CUDA / HIP resident decoders implement (default: absent,
    // which keeps the read-before-stage path above, so a decoder without it falls back to sync blocks).
    // - resolves_lag_start(): run-time capability (the device ring, the accepted-length rollback and two reply slots
    //   are bound).
    // - stage_resident_slot_rows(lanes, ids, top, stops, keep, usable, true) while round N's reply is still deferred:
    //   each lane's window starts at committed + keep_N with keep_N read on the device; ids holds kLagPlaceholderId and
    //   the device writes the inputs it used there (anchor = N's pick at keep_N - 1, then the ring's drafts) by the
    //   time collect_deferred_reply() returns for this round. Replies are collected oldest first.
    // - commit_slot_rows of head N with keep == keep_N keeps the lane's lagged window as staged (slot_lag_kept true,
    //   no re-run); with keep < keep_N (a host cut) the device rolls N back to keep and drops the window (keep 0).
    static constexpr bool kResolvedLag = kDeviceLag &&
        requires(const Decoder& decoder) { { decoder.resolves_lag_start() } -> std::convertible_to<bool>; };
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
    static constexpr bool kStepped = kEmitsFirst && SteppedPromptDecoder<Decoder>;
    static constexpr bool kEmbedRows = requires(Decoder& decoder, std::span<const std::uint32_t> tokens,
                                               const session::EmbedSplice& splice) {
        { Decoder::embed_width() } -> std::convertible_to<unsigned>;
        { decoder.prefill_slot_spliced(0U, tokens, true, true, splice) } -> std::convertible_to<unsigned>;
    };
    [[nodiscard]] bool has_embed_lanes() const {
        return std::ranges::any_of(lane_embeds_, [](const auto& table) { return static_cast<bool>(table); });
    }
    static constexpr bool kPlainPrefill = requires(Decoder& decoder, std::span<const std::uint32_t> tokens) {
        decoder.prefill_slot(std::uint32_t{}, tokens, bool{});
    };
    static constexpr bool kCoForward = requires(const Decoder& view, const CohortPrefillScope& scope) {
        { view.co_forward_limits() } -> std::same_as<ForwardPromptRows>;
        { view.co_forward_prompt_eligible(scope) } -> std::same_as<bool>;
    };
    static constexpr bool kPromptWindows = kMixed && requires(Decoder& decoder) {
        decoder.begin_prompt_window(unsigned{});
    };
    // A decoder whose prompt rows take a route of their own learns which staged lanes hold prompt-window rows
    // (CohortGroup::prompt_window) for one staging call; empty spans clear the roles.
    static constexpr bool kPromptRoles = kPromptWindows && requires(Decoder& decoder, std::span<const SlotRows> lanes,
                                                                    std::span<const std::uint8_t> roles) {
        decoder.mark_prompt_windows(lanes, roles);
    };
    struct PromptRoleScope {
        Decoder* decoder;
        ~PromptRoleScope() {
            if constexpr (kPromptRoles)
                if (decoder) decoder->mark_prompt_windows({}, {});
        }
    };
    static constexpr bool kLegacyCoForward = kCoForward && requires(Decoder& decoder,
        std::span<const CohortForwardMember> members, std::span<std::uint32_t> top) {
        decoder.forward_slots_with_prompts(members, top, std::size_t{});
    };
    static constexpr bool kStageMixedForward = kCoForward && requires(Decoder& decoder,
            const MixedForwardBatch& batch, std::span<std::uint32_t> top) {
        decoder.forward_slots_mixed(batch, top);
    };
    static constexpr bool kPackedPromptPieces = requires(Decoder& decoder, const Decoder& view,
        std::span<const CohortPrompt> chunks, std::span<std::uint32_t> top) {
        { view.can_group_co_forward_piece(std::size_t{}) } -> std::same_as<bool>;
        decoder.prefill_group_chunks(chunks, top);
    };
    static constexpr bool kPhasePrograms = kCoForward && kPackedPromptPieces;
    // A decoder without the trait runs the generic phase programs (set_phase_program) on lone pieces.
    static constexpr bool kGenericPhases = !kCoForward;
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
    static constexpr bool kForks = requires(Decoder& decoder) {
        { decoder.fork_slot(std::uint32_t{}, std::uint32_t{}, std::uint64_t{}) } -> std::convertible_to<bool>;
    };
    static constexpr bool kPagedPrefix = requires(Decoder& decoder, const CohortPrefixImage& image) {
        { decoder.capture_slot_prefix(std::uint32_t{}, std::uint64_t{}) } -> std::same_as<std::unique_ptr<const CohortPrefixImage>>;
        { decoder.restore_slot_prefix(std::uint32_t{}, std::uint64_t{}, image) } -> std::convertible_to<bool>;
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

    struct PhasePromptReply {
        std::uint32_t lane;
        std::uint32_t top;
        std::vector<float> logits;
    };

    [[nodiscard]] const PhasePromptReply* phase_prompt_reply(std::uint32_t lane) const noexcept {
        const auto at = std::ranges::find(phase_prompt_replies_, lane, &PhasePromptReply::lane);
        return at == phase_prompt_replies_.end() ? nullptr : &*at;
    }

    [[nodiscard]] static CohortPrefillScope phase_prompt_scope(const CohortPrompt& member) noexcept {
        return {member.prompt_rows != 0U ? member.prompt_rows : member.tokens.size(), member.positions, member.final};
    }

    [[nodiscard]] std::size_t phase_prompt_prefix(std::span<const CohortPrompt> prompts,
                                                  const PrefillGroupCapacity& capacity) const requires(kPackedPromptPieces) {
        if (prompts.empty()) return 0U;
        const auto route = [&](const CohortPrompt& member) {
            const auto scope = phase_prompt_scope(member);
            return prompt_route_class_scoped(scope.prompt_rows, scope.positions);
        };
        const auto first_route = route(prompts.front());
        if (!capacity.accepts(first_route)) return 0U;
        std::size_t count = 0U;
        std::uint64_t room = capacity.rows;
        for (const auto& member : prompts) {
            const auto rows = member.tokens.size();
            if (count >= capacity.members || rows > room || route(member) != first_route ||
                !decoder_->can_group_co_forward_piece(rows)) break;
            room -= rows;
            ++count;
        }
        return count;
    }

    // Both programs use the ordinary entry points and share the same device
    // stream. Preserve any requested prompt score before the decode reuses its
    // scratch. Publish prompt replies only after both programs have succeeded.
    void verify_phase_programs(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                               std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
                               ForwardPromptRows limits) requires(kPackedPromptPieces || kGenericPhases) {
        before_work();
        validate_decode_groups(groups, tokens, top);
        limits.validate_combined_rows(prompts, tokens.size());
        if (limits.members != 0U && prompts.size() + groups.size() > limits.members)
            throw std::invalid_argument("fixed KV cohort: mixed iteration exceeds its capacity");
        std::size_t prompt_rows = 0;
        for (const auto& member : prompts) {
            if (member.lane >= lanes_ || active_slots_[member.lane] != 0U || member.tokens.empty() ||
                member.tokens.size() > limits.piece(member.first) || member.tokens.size() > limits.rows - prompt_rows)
                throw std::invalid_argument("fixed KV cohort: invalid mixed iteration prompt");
            active_slots_[member.lane] = 1U;
            prompt_rows += member.tokens.size();
        }
        auto& replies = phase_prompt_scratch_;
        replies.clear();
        replies.reserve(prompts.size());
        const auto retain = [&](const CohortPrompt& member, unsigned pick, unsigned score_row) {
            if (!member.final) return;
            replies.push_back({member.lane, pick, {}});
            if constexpr (kReadsLogits) {
                if (member.reads_scores) {
                    const auto scores = read_row(member.lane, score_row);
                    replies.back().logits.assign(scores.begin(), scores.end());
                }
            }
        };
        const auto capacity = prompt_group_capacity().single_pass();
        CohortVerifyWork prefill_work{};
        while (!prompts.empty()) {
            const auto& first = prompts.front();
            std::size_t count = 1U, rows = 0U;
            if constexpr (kPackedPromptPieces) {
                if (emits_first_) count = std::max(std::size_t{1U}, phase_prompt_prefix(prompts, capacity));
            }
            if (count == 1U) {
                rows = first.tokens.size();
                prefill_request(first.lane, first.tokens, first.first, phase_prompt_scope(first));
                if (emits_first_ && first.final) retain(first, prefill_top(first.lane), 0U);
            } else if constexpr (kPackedPromptPieces) {
                const auto chunks = prompts.first(count);
                auto lease = lease_prefill_group(chunks);
                withdraw();
                for (const auto& member : chunks) {
                    if (prefill_policy_) prefill_policy_(*decoder_, phase_prompt_scope(member), member.first);
                    if (member.first) generations_[member.lane] = {};
                    rows += member.tokens.size();
                }
                co_forward_top_.resize(static_cast<std::size_t>(std::ranges::count_if(chunks, &CohortPrompt::final)));
                decoder_->prefill_group_chunks(chunks, co_forward_top_);
                if (lease) lease->complete();
                unsigned score_row = 0U;
                for (const auto& member : chunks) {
                    if (!member.final) continue;
                    retain(member, co_forward_top_[score_row], score_row);
                    ++score_row;
                }
            }
            prefill_work.physical_rows += static_cast<std::uint32_t>(rows);
            prefill_work.max_pass_rows = std::max(prefill_work.max_pass_rows, static_cast<std::uint32_t>(rows));
            ++prefill_work.passes;
            ++prefill_work.eager;
            prompts = prompts.subspan(count);
        }
        if (!groups.empty()) {
            verify(groups, tokens, top);
            if (verify_work_.passes == 0U) {
                verify_work_.passes = 1U;
                verify_work_.max_pass_rows = static_cast<std::uint32_t>(tokens.size());
            }
        }
        withdraw_prefill_reply();
        phase_prompt_replies_.swap(replies);
        verify_work_.physical_rows = std::max(verify_work_.physical_rows, static_cast<std::uint32_t>(tokens.size())) +
            prefill_work.physical_rows;
        verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, prefill_work.max_pass_rows);
        verify_work_.passes += prefill_work.passes;
        verify_work_.eager += prefill_work.eager;
    }

    void withdraw_prefill_reply() noexcept {
        prefill_lane_ = kNoLane;
        group_lanes_.clear();
        if constexpr (kPackedPromptPieces || kGenericPhases) phase_prompt_replies_.clear();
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

    void release_slot(std::uint32_t lane) {
        if constexpr (kReleases) decoder_->release_slot(lane);
    }

    // Deferred releases (kReleases) reach the decoder once no window is staged.
    void flush_releases() {
        if constexpr (kReleases) {
            if (staged_) return;
            auto lanes = std::move(pending_releases_);
            pending_releases_.clear();
            for (const auto lane : lanes) release_slot(lane);
        }
    }

    void decode(std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, bool reads_scores) {
        if constexpr (kDecodeScoreReaderSet)
            decoder_->decode_slots_with_score_readers(window_, tokens, top, decode_score_readers_);
        else if constexpr (kScoreReads)
            decoder_->decode_slots(window_, tokens, top, reads_scores);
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
        if constexpr (kLaggedStage) {
            if (lag_head_) {
                // Last staged, first restored: the lagged round, then the head below.
                if (mixed_staged_) decoder_->abort_lagged_slot_rows(std::span<const SlotRows>(mixed_lanes_));
                mixed_staged_ = false;
                restore_lag_head();
            }
        }
        if constexpr (kMixed) {
            if (mixed_staged_) {
                mixed_keep_.assign(mixed_lanes_.size(), 0U);
                commit_mixed_lanes();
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
        mixed_score_readers_.clear();
        mixed_prompt_windows_.clear();
        window_tokens_.clear();
        bool packed_scores = !usable.empty() && resident_inputs.empty() && wide_verify_plan().rows != 0U &&
            std::ranges::any_of(groups, &CohortGroup::reads_scores);
        if constexpr (kMixedScoreReads) {
            const auto scored_rows = max_scored_verify_rows();
            const auto score_limit = scored_rows == 0U ? max_batch_verify_rows() : scored_rows;
            packed_scores |= tokens.size() <= score_limit && decoder_->mixed_slot_scores_supported();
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
                if constexpr (kDecodeScoreReaderSet) decode_score_readers_.push_back(group.reads_scores);
            } else {
                if (group.reads_scores && (!stage_scores || (group.rows != 1U && !(kWindowSamples && packed_scores) && !(kWindowLogits && kStageWholeRound))))
                    throw std::logic_error("fixed KV cohort: a verify window is greedy-only (no readable scores)");
                reads_scores = reads_scores || group.reads_scores;
                groups_.push_back(static_cast<std::uint32_t>(windows_.size()));
                windows_.push_back({group.lane, group.lane, static_cast<std::uint32_t>(offset), group.rows, group.reads_scores});
                mixed_lanes_.push_back({group.lane, group.rows});
                mixed_prompt_windows_.push_back(static_cast<std::uint8_t>(group.prompt_window));
                if constexpr (kMixedScoreReaderSet) mixed_score_readers_.push_back(group.reads_scores);
                else if (!usable.empty()) mixed_score_readers_.push_back(group.reads_scores);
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
            // The role of each staged lane's rows (prompt window or generated) holds for this staging call only.
            const bool prompt_roles = kPromptRoles && std::ranges::any_of(mixed_prompt_windows_, [](auto p) { return p != 0U; });
            if constexpr (kPromptRoles)
                if (prompt_roles) decoder_->mark_prompt_windows(lanes, mixed_prompt_windows_);
            const PromptRoleScope roles{prompt_roles ? decoder_.get() : nullptr};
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
                if (!usable.empty() && reads_scores) {
                    if constexpr (requires { decoder_->stage_wide_slot_rows(lanes, std::span<std::uint32_t>(window_tokens_),
                            top, stops, keep, usable, std::span<const std::uint8_t>(mixed_score_readers_)); })
                        decoder_->stage_wide_slot_rows(lanes, window_tokens_, packed_top, stops, keep, usable,
                                                       mixed_score_readers_);
                    else throw std::logic_error("fixed KV cohort: no wide resident score reader");
                } else if (!usable.empty()) {
                    if constexpr (kLaggedStage) {
                        if (stage_lagged_)
                            decoder_->stage_resident_slot_rows(lanes, window_tokens_, packed_top, stops, keep, usable,
                                                               true);
                        else
                            decoder_->stage_resident_slot_rows(lanes, window_tokens_, packed_top, stops, keep, usable);
                    } else {
                        decoder_->stage_resident_slot_rows(lanes, window_tokens_, packed_top, stops, keep, usable);
                    }
                }
                else if constexpr (kMixedScoreReaderSet)
                    decoder_->stage_slot_rows_with_score_readers(lanes, window_tokens_, packed_top,
                                                                  mixed_score_readers_, stops, keep);
                else decoder_->stage_slot_rows(lanes, window_tokens_, packed_top, reads_scores, stops, keep);
            } else if constexpr (kMixedScoreReaderSet) {
                decoder_->stage_slot_rows_with_score_readers(lanes, window_tokens_, packed_top,
                                                              mixed_score_readers_, stops, keep);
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
            if constexpr (kLaggedStage) {
                if (stage_lagged_ && lag_head_) {
                    // The lagged stage failed: a decoder stage that threw unwound its own lag windows; one that
                    // completed is rolled back here (a failing rollback poisons the decoder lanes). Round N is the
                    // pending round again, still committable.
                    if (mixed_staged_) {
                        try {
                            decoder_->abort_lagged_slot_rows(std::span<const SlotRows>(mixed_lanes_));
                        } catch (...) {
                        }
                    }
                    mixed_staged_ = false;
                    restore_lag_head();
                    throw;
                }
            }
            try {
                discard_staged();
            } catch (...) {
            }
            withdraw();
            throw;
        }
        verify_pending_ = true;
    }

    // Commits mixed_lanes_ with mixed_keep_. A lane whose lagged window was dropped by its head's commit (restored
    // under a partial keep, or under a host cut with device-positioned lag) holds no staged rows any more: it is left
    // out, and it may only keep zero rows. A repaired window commits any prefix.
    void commit_mixed_lanes() {
        if (lag_dropped_.empty()) {
            decoder_->commit_slot_rows(std::span<const SlotRows>(mixed_lanes_),
                                       std::span<const std::uint32_t>(window_tokens_),
                                       std::span<const std::uint32_t>(mixed_keep_));
            return;
        }
        for (std::size_t i = 0; i < mixed_lanes_.size(); ++i)
            if (lag_dropped_[i] != 0U && mixed_keep_[i] != 0U)  // refused before any lane is committed
                throw std::logic_error("fixed KV cohort: a lagged window restored by its head keeps zero rows");
        std::vector<SlotRows> lanes;
        std::vector<std::uint32_t> tokens, keep;
        std::size_t at = 0;
        for (std::size_t i = 0; i < mixed_lanes_.size(); ++i) {
            const auto rows = mixed_lanes_[i].rows;
            if (lag_dropped_[i] == 0U) {
                lanes.push_back(mixed_lanes_[i]);
                keep.push_back(mixed_keep_[i]);
                tokens.insert(tokens.end(), window_tokens_.begin() + static_cast<std::ptrdiff_t>(at),
                              window_tokens_.begin() + static_cast<std::ptrdiff_t>(at + rows));
            }
            at += rows;
        }
        lag_dropped_.clear();
        if (!lanes.empty())
            decoder_->commit_slot_rows(std::span<const SlotRows>(lanes), std::span<const std::uint32_t>(tokens),
                                       std::span<const std::uint32_t>(keep));
    }

    // The resident round may be staged on the lag slot over the pending round: switch on, a decoder with the ring, a
    // whole mixed round staged (no one-row decode lanes, no score reads, no selected commit) and no lagged round yet.
    [[nodiscard]] bool can_stage_lagged() const {
        if constexpr (kLaggedStage) {
            if (!spec_lagged_commit_enabled() || lag_head_ || !verify_pending_ || !mixed_staged_ ||
                !window_.empty() || mixed_scores_ready_ || !lag_dropped_.empty())
                return false;
            if constexpr (kSelectedCommit)
                if (decoder_->selected_commit_pending()) return false;
            return std::ranges::none_of(windows_, &Window::reads_scores);
        }
        return false;
    }

    // Round N+1 (groups) covers the slots of the pending round N in the same order and reads no scores.
    [[nodiscard]] bool lagged_groups_match(std::span<const CohortGroup> groups) const {
        if (groups.size() != mixed_lanes_.size()) return false;
        for (std::size_t i = 0; i < groups.size(); ++i)
            if (groups[i].lane != mixed_lanes_[i].slot || groups[i].reads_scores) return false;
        return true;
    }

    [[nodiscard]] bool lag_waited(unsigned id) const noexcept {
        for (const auto& [ticket, waited] : lag_waits_)
            if (ticket == id) return waited;
        return true;
    }
    void note_lag_wait(unsigned id, bool waited) noexcept {
        lag_waits_[id % lag_waits_.size()] = {id, waited};
        ++lag_counters_.reads;
        if (waited) ++lag_counters_.blocked;
    }

    // True when the decoder resolves a lagged round's start on the device (kResolvedLag, run-time capability).
    [[nodiscard]] bool resolving_lag() const {
        if constexpr (kResolvedLag) return spec_lagged_commit_enabled() && decoder_->resolves_lag_start();
        return false;
    }

    [[nodiscard]] bool reply_queued(unsigned id) const noexcept {
        for (unsigned q = 0; q < lag_replies_; ++q)
            if (lag_reply_ids_[q] == id) return true;
        return false;
    }

    // Reads the oldest deferred reply; a resolved round's inputs (written by the device into its staged ids) are kept
    // for resident_round_inputs. The oldest uncommitted round is the head when a lagged round is staged over it.
    void collect_lag_reply() {
        if constexpr (kDeviceLag) {
            if (lag_replies_ == 0U) return;
            const auto id = lag_reply_ids_[0];
            lag_reply_ids_[0] = lag_reply_ids_[1];
            --lag_replies_;
            note_lag_wait(id, decoder_->collect_deferred_reply());
            auto& entry = lag_inputs_[id % lag_inputs_.size()];
            if (entry.id == id && entry.resolved) {
                const auto& src = lag_head_ ? lag_head_->tokens : window_tokens_;
                if (src.size() != entry.tokens.size())
                    throw std::logic_error("fixed KV cohort: a resolved lagged round changed its rows");
                std::ranges::copy(src, entry.tokens.begin());
            }
        }
    }

    // Before any other backend work on the lanes: the sync-block round is staged and every deferred reply read.
    void settle_device_lag() {
        if constexpr (kDeviceLag) {
            if (lag_stage_ && !(staged_ && verify_pending_)) realize_lag_stage();
            while (lag_replies_ != 0U) collect_lag_reply();
        }
    }

    // A host placeholder that reaches a stage the device does not resolve: the lane's previous row (a proposal only,
    // the target's greedy picks decide the ids), so no out-of-vocabulary id is ever staged.
    void fill_placeholders(std::span<const CohortGroup> groups, std::span<std::uint32_t> tokens) const noexcept {
        std::size_t at = 0U;
        for (const auto& group : groups) {
            for (std::uint32_t r = 0; r < group.rows && at + r < tokens.size(); ++r)
                if (tokens[at + r] == kLagPlaceholderId) tokens[at + r] = r == 0U ? 0U : tokens[at + r - 1U];
            at += group.rows;
        }
    }

    // Runs one resident round with its reply deferred (read at collect).
    void verify_deferred(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                         std::span<std::uint32_t> keep, std::span<std::uint32_t> usable, unsigned id,
                         bool resolved = false) {
        if constexpr (kDeviceLag) {
            const bool earlier = decoder_->deferred_reply_pending();
            if (earlier && !resolved) throw std::logic_error("fixed KV cohort: a round over an unread reply");
            decoder_->defer_resident_reply(true);
            try {
                verify_resident_greedy(groups, tokens, top, stops, keep, usable);
            } catch (...) {
                decoder_->defer_resident_reply(false);
                throw;
            }
            decoder_->defer_resident_reply(false);
            auto& entry = lag_inputs_[id % lag_inputs_.size()];
            entry.id = id;
            entry.resolved = resolved;
            if (resolved) entry.tokens.assign(tokens.begin(), tokens.end());
            // A resolved round's reply is always deferred (the contract); otherwise the decoder may answer at once.
            if (resolved || decoder_->deferred_reply_pending()) {
                if (lag_replies_ >= lag_reply_ids_.size())
                    throw std::logic_error("fixed KV cohort: more deferred replies than reply slots");
                lag_reply_ids_[lag_replies_++] = id;
                ++lag_counters_.deferred;
            } else {
                note_lag_wait(id, resident_reply_waits().blocked());
            }
            lag_prev_groups_.assign(groups.begin(), groups.end());
            lag_prev_top_ = top;
            lag_prev_keep_ = keep;
        }
    }

    // The sync block: round N committed, the held round is staged at the committed frontier and read now.
    void realize_lag_stage() {
        if constexpr (kDeviceLag) {
            if (staged_ && verify_pending_)
                throw std::logic_error("fixed KV cohort: a held lagged round needs its head committed");
            auto held = std::move(*lag_stage_);
            lag_stage_.reset();
            resident_reply_waits().begin();
            verify_resident_greedy(held.groups, held.tokens, held.top, held.stops, held.keep, held.usable);
            note_lag_wait(held.id, resident_reply_waits().blocked());
            lag_prev_groups_ = std::move(held.groups);
            lag_prev_top_ = held.top;
            lag_prev_keep_ = held.keep;
        }
    }

    ResidentTicket submit_device_lag(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                     std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                     std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        if constexpr (kDeviceLag) {
            if (lag_stage_ && !(staged_ && verify_pending_)) realize_lag_stage();
            // Device-resolved start: N+1 over the staged round N, N unread, any keep in N. The placeholders go to the
            // device as they are; it resolves start, anchor and drafts from keep_N and writes them back by collect.
            if (resolving_lag() && staged_ && verify_pending_ && !lag_stage_ && lag_replies_ <= 1U &&
                can_stage_lagged() && lagged_groups_match(groups)) {
                const unsigned id = ++lag_ticket_;
                resident_reply_waits().begin();
                ++lag_counters_.lagged;
                ++lag_counters_.resolved;
                verify_deferred(groups, tokens, top, stops, keep, usable, id, true);
                return {id, false, true};
            }
            settle_device_lag();
            const unsigned id = ++lag_ticket_;
            resident_reply_waits().begin();
            lag_tokens_.assign(tokens.begin(), tokens.end());
            if (!(staged_ && verify_pending_)) {
                // Nothing in flight: the round itself, its reply deferred.
                fill_placeholders(groups, lag_tokens_);
                verify_deferred(groups, lag_tokens_, top, stops, keep, usable, id);
                return {id, false, true};
            }
            // Round N is staged and read. N+1's windows from the drafter's ring, when it covers them.
            lag_lanes_.clear();
            for (const auto& group : groups) lag_lanes_.push_back({group.lane, group.rows});
            bool at_head = false;
            const bool ring = can_stage_lagged() && lagged_groups_match(groups) &&
                decoder_->lagged_ring_inputs(std::span<const SlotRows>(lag_lanes_), lag_tokens_, at_head);
            if (ring && at_head) {
                ++lag_counters_.lagged;
                fill_placeholders(groups, lag_tokens_);
                verify_deferred(groups, lag_tokens_, top, stops, keep, usable, id);
                return {id, false, true};
            }
            // Sync block: held until N commits. Without ring rows, each window's anchor is N's bonus (its pick at
            // the kept row); the rows after it are proposals only (the target's greedy picks decide the ids).
            if (!ring) {
                std::size_t at = 0U, at_prev = 0U;
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    if (i < lag_prev_groups_.size() && lag_prev_groups_[i].lane == groups[i].lane &&
                        i < lag_prev_keep_.size() && lag_prev_keep_[i] != 0U)
                        lag_tokens_[at] = lag_prev_top_[at_prev + lag_prev_keep_[i] - 1U];
                    at += groups[i].rows;
                    if (i < lag_prev_groups_.size()) at_prev += lag_prev_groups_[i].rows;
                }
            }
            fill_placeholders(groups, lag_tokens_);
            ++lag_counters_.sync_blocks;
            lag_stage_.emplace(LagStage{id, std::vector<CohortGroup>(groups.begin(), groups.end()), lag_tokens_, top,
                                        keep, usable, std::vector<std::span<const std::uint32_t>>(stops.begin(),
                                                                                                    stops.end())});
            return {id, false, true};
        }
        return {};
    }

    // Admission of a resident round while round N is staged: the same conditions stage_lagged_over_head checks, on
    // the proposals (one greedy proposal per lane of N, same order).
    [[nodiscard]] bool lagged_round_admits(std::span<const CohortProposal> lanes) const {
        if (!can_stage_lagged() || lanes.size() != mixed_lanes_.size()) return false;
        for (std::size_t i = 0; i < lanes.size(); ++i)
            if (lanes[i].lane != mixed_lanes_[i].slot || lanes[i].output != CohortOutput::greedy ||
                lanes[i].sampler != nullptr)
                return false;
        return true;
    }

    // Moves the pending round N into lag_head_ when round N+1 (groups) covers the same slots in the same order.
    bool stage_lagged_over_head(std::span<const CohortGroup> groups) {
        if constexpr (kLaggedStage) {
            if (!can_stage_lagged() || !lagged_groups_match(groups)) return false;
            lag_head_.emplace(LagHead{std::move(mixed_lanes_), std::move(window_tokens_), std::move(groups_),
                                      std::move(windows_)});
            mixed_lanes_.clear();
            window_tokens_.clear();
            mixed_staged_ = false;  // staged_ stays: the decoder holds the head
            withdraw();
            return true;
        }
        return false;
    }

    // Undo of stage_lagged_over_head once the lagged round is gone: the head is the pending round again.
    void restore_lag_head() {
        if constexpr (kLaggedStage) {
            withdraw();
            auto head = std::move(*lag_head_);
            lag_head_.reset();
            mixed_lanes_ = std::move(head.lanes);
            window_tokens_ = std::move(head.tokens);
            groups_ = std::move(head.groups);
            windows_ = std::move(head.windows);
            mixed_staged_ = true;
            verify_pending_ = true;
        }
    }

    // Commit of round N under a lagged round N+1: one commit_slot_rows call, whose ring promotes the lagged window of a
    // lane that keeps all its rows and restores it otherwise (then commits the kept prefix as the synchronous path).
    void commit_lag_head(std::span<const std::uint32_t> keep, bool allow_abort) {
        if constexpr (kLaggedStage) {
            auto& head = *lag_head_;
            if (keep.size() != head.groups.size())
                throw std::logic_error("fixed KV cohort: commit needs one kept count per verify group");
            for (std::size_t g = 0; g < head.groups.size(); ++g) {
                if (!allow_abort && keep[g] == 0U)
                    throw std::logic_error("fixed KV cohort: a commit must keep the guaranteed row");
                if (keep[g] > head.windows.at(head.groups[g]).rows)
                    throw std::logic_error("fixed KV cohort: a window keeps at most its staged rows");
            }
            std::vector<std::uint32_t> head_keep(head.lanes.size(), 0U);
            for (std::size_t g = 0; g < head.groups.size(); ++g)
                if (head.windows[head.groups[g]].lane != kNoLane) head_keep[head.groups[g]] = keep[g];
            lag_dropped_.reserve(mixed_lanes_.size());  // no allocation after the decoder commit
            decoder_->commit_slot_rows(std::span<const SlotRows>(head.lanes),
                                       std::span<const std::uint32_t>(head.tokens),
                                       std::span<const std::uint32_t>(head_keep));
            // Lanes are in the same order in both rounds (stage_lagged_over_head).
            lag_dropped_.assign(mixed_lanes_.size(), 0U);
            bool any_dropped = false;
            for (std::size_t i = 0; i < head.lanes.size(); ++i) {
                bool dropped = head_keep[i] != head.lanes[i].rows;
                // A decoder with device-positioned lag windows repairs a lane's window at committed + keep (it then
                // commits any prefix); only the lanes it reports dropped (keep 0 under a host cut) keep zero rows.
                if constexpr (kPositionedLag) dropped = !decoder_->slot_lag_kept(head.lanes[i].slot);
                if (mixed_staged_ && dropped) lag_dropped_[i] = any_dropped = true;
            }
            if (!any_dropped) lag_dropped_.clear();
            lag_head_.reset();
            if (!mixed_staged_) {  // the lagged stage never completed: nothing is staged now
                staged_ = false;
                lag_dropped_.clear();
                withdraw();
                flush_releases();
            }
        }
    }

    void withdraw() noexcept {
        verify_work_ = {};
        co_forward_scores_.reset();
        group_score_offset_ = 0U;
        mixed_scores_ready_ = false;
        window_.clear();
        window_rows_.clear();
        decode_score_readers_.clear();
        windows_.clear();
        groups_.clear();
        verify_pending_ = false;
        withdraw_prefill_reply();
    }

    // Position of the lane among the last group's members (its score row), or kNoLane.
    [[nodiscard]] std::uint32_t group_row(std::uint32_t lane) const noexcept {
        if (lane == kNoLane) return kNoLane;
        const auto at = std::ranges::find(group_lanes_, lane);
        return at == group_lanes_.end() ? kNoLane : static_cast<std::uint32_t>(at - group_lanes_.begin());
    }

    std::span<const float> read_row(std::uint32_t lane, std::uint32_t row) {
        require_prefill_idle();
        logits_.resize(decoder_->logit_width());
        // Retained score buffers can verify their producer against the logical
        // lane as well as the packed row. Legacy decoders own only a row span.
        if constexpr (requires { decoder_->read_slot_logits(lane, row, std::span<float>(logits_)); })
            decoder_->read_slot_logits(lane, row, logits_);
        else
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
    const char* fixed_weight_route_ = nullptr;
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
    std::vector<PhasePromptReply> phase_prompt_replies_, phase_prompt_scratch_;
    std::vector<CohortForwardMember> co_forward_members_;
    std::vector<std::uint32_t> co_forward_top_;
    PhaseProgram phase_{};  // set_phase_program (decoders without a co-forward trait)
    // The one-lane verify window (kWindows): its lane (kNoLane once released), slot, first token index and rows.
    std::vector<std::uint8_t> decode_score_readers_, mixed_score_readers_;
    std::vector<std::uint8_t> mixed_prompt_windows_;  // per mixed_lanes_ entry: CohortGroup::prompt_window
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
    // kLaggedStage: round N (the ring head) while round N+1 is staged on the lag slots; lag_dropped_ marks the lanes of
    // N+1 whose window the head's partial commit restored; stage_lagged_ routes verify_mixed to the lag slot.
    struct LagHead {
        std::vector<SlotRows> lanes;
        std::vector<std::uint32_t> tokens;
        std::vector<std::uint32_t> groups;
        std::vector<Window> windows;
    };
    std::optional<LagHead> lag_head_;
    std::vector<std::uint8_t> lag_dropped_;
    bool stage_lagged_ = false;
    // Device lag (kDeviceLag): the sync-block round waiting for its head's commit, the deferred reply's ticket,
    // round N's picks and keeps (the caller's storage, live until N + 2) and the waits per ticket.
    struct LagStage {
        unsigned id = 0U;
        std::vector<CohortGroup> groups;
        std::vector<std::uint32_t> tokens;
        std::span<std::uint32_t> top, keep, usable;
        std::vector<std::span<const std::uint32_t>> stops;
    };
    std::optional<LagStage> lag_stage_;
    unsigned lag_ticket_ = 0U;
    // Deferred replies in flight, oldest first (two reply slots), and the resolved inputs of resolved rounds by ticket.
    std::array<unsigned, 2U> lag_reply_ids_{};
    unsigned lag_replies_ = 0U;
    struct LagInputs {
        unsigned id = 0U;
        bool resolved = false;
        std::vector<std::uint32_t> tokens;
    };
    std::array<LagInputs, 4U> lag_inputs_{};
    std::array<std::pair<unsigned, bool>, 4U> lag_waits_{};
    std::vector<CohortGroup> lag_prev_groups_;
    std::span<const std::uint32_t> lag_prev_top_, lag_prev_keep_;
    std::vector<std::uint32_t> lag_tokens_;
    std::vector<SlotRows> lag_lanes_;
    DeviceLagCounters lag_counters_;
    std::vector<std::uint32_t> pending_releases_;  // kReleases: lanes released while a window was staged
    std::vector<CohortSample> round_samples_;      // kRoundSamples: the round's entries with score rows for lanes
    std::vector<float> logits_;
    // emits-first: the lane of the last prefill call and its first id, valid until the next backend call; kept apart
    // from the verify window, so a commit right after a prefill is refused.
    std::uint32_t prefill_lane_ = kNoLane, prefill_top_ = 0;
    std::vector<std::shared_ptr<const session::EmbedTable>> lane_embeds_;
    SteppedPrompts stepped_;  // kStepped: the lanes' open whole-prompt tasks and held continuations
    // The last grouped prefill: member lanes in score row order (kNoLane = released since) and their first ids.
    std::vector<std::uint32_t> group_lanes_, group_tops_, group_slots_;
    std::vector<std::span<const std::uint32_t>> group_prompts_;
    bool emits_first_ = kEmitsFirst;  // the served route (kSelectsRoute: the decoder's identity)
};

} // namespace strix::serve
