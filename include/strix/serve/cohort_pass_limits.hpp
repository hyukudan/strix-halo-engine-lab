#pragma once

#include "strix/profile/decline.hpp"
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/serve/fixed_spec_round.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

namespace strix::serve {

// Only native routes whose arithmetic is width invariant bind this setting.
[[nodiscard]] bool wide_cohort_rows_enabled();
// An opt-in width can replace a default while retaining an explicit width or a route's fixed geometry. The engine names
// its own opt-in `setting` (default off): STRIX_SERVE_WIDE_ROWS is default-on for the engines that bound it, and one
// switch never carries two defaults.
[[nodiscard]] unsigned bind_wide_cohort_rows(const char* setting, unsigned rows, unsigned wide_rows, bool explicit_rows,
                                              const char* unavailable = nullptr);

// Opt-in greedy verify. The reservation and the scheduler use the same
// physical bucket as the graph owner.
struct WideVerifyPlan {
    static constexpr unsigned max_rows = exec::kWideVerifyMaxRows;
    static constexpr unsigned max_drafts = 7U;
    static constexpr unsigned lane_rows = 1U + max_drafts;
    static constexpr unsigned max_lanes = max_rows / lane_rows;
    static_assert(FixedSpecRound::depth == max_drafts && FixedSpecRound::lane_rows == lane_rows &&
                  FixedSpecRound::max_rows == max_rows);
    static constexpr auto control = "STRIX_SERVE_WIDE_VERIFY";
    // Zero-flag default per tier {FAST, TURBO}: data, flipped only by the
    // AB+BA C1/C8/C32/C64 receipt of its own route. With
    // the switch unset the admission below still decides; an admitted plan
    // prints strix-wide-verify/v1 and the reservation receipt at startup.
    static constexpr bool default_on_fast = false, default_on_turbo = false;
    [[nodiscard]] static constexpr bool default_on(profile::Name tier) noexcept {
        return tier == profile::Name::fast ? default_on_fast : tier == profile::Name::turbo && default_on_turbo;
    }
    unsigned rows = 0U;
    unsigned tap_rows = 0U;

    [[nodiscard]] constexpr unsigned draft_room(std::uint64_t position) const noexcept {
        if (tap_rows == 0U) return max_drafts;
        if (position >= tap_rows) return 0U;
        return std::min(max_drafts, static_cast<unsigned>(tap_rows - position - 1U));
    }

    [[nodiscard]] static constexpr WideVerifyPlan resolve(profile::Name tier, bool eligible,
                                                           unsigned capacity, bool requested) noexcept {
        if (!requested || !eligible || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
        const auto cap = std::bit_floor(std::min(capacity, max_rows));
        return {cap >= 2U * lane_rows ? cap : 0U};
    }

    static void decline(const char* reason, std::string_view model) {
        profile::record_decline({control, "on", "off", profile::DeclineOrigin::backend,
            std::string(model), reason}, std::cerr);
    }

    struct Admission {
        bool packed_target, stable_weights, fixed_arithmetic, dflash, grouped_verify;
        unsigned slots;
    };

    [[nodiscard]] static WideVerifyPlan from_env(profile::Name tier, Admission input, unsigned capacity,
                                               std::string_view model) {
        // STRIX_SERVE_FIXED_ROUND (bound at serve load) makes the wide plan the default of its tier.
        if (!envcfg::flag(control, default_on(tier) || FixedSpecRound::implied(tier), EnvFlagMatch::exact)) return {};
        const char* reason = tier != profile::Name::fast && tier != profile::Name::turbo ? "requires FAST or TURBO"
            : input.slots < 2U ? "requires at least two resident slots"
            : !input.packed_target ? "requires packed target decode"
            : !input.stable_weights ? "requires a fully resident target bank"
            : !input.fixed_arithmetic ? "width-dependent arithmetic trial selected"
            : !input.dflash ? "requires a resident DFlash drafter"
            : !input.grouped_verify ? "resident grouped MoE must include verify"
            : capacity < 2U * lane_rows ? "row budget below M16" : nullptr;
        if (reason) {
            decline(reason, model);
            return {};
        }
        return resolve(tier, true, capacity, true);
    }

    static void report_reservation(WideVerifyPlan requested, WideVerifyPlan admitted, unsigned lanes,
                                   std::uint64_t row_bytes, std::uint64_t window_bytes, std::uint64_t slot_bytes,
                                   std::uint64_t first_slot_device_bytes, std::uint64_t free_bytes,
                                   std::string_view decline) {
        if (requested.rows == 0U) return;
        std::cerr << "strix-wide-verify-reservation/v1 requested_rows=" << requested.rows
                  << " admitted_rows=" << admitted.rows << " slots=" << lanes
                  << " target_row_bytes=" << row_bytes << " window_program_bytes=" << window_bytes
                  << " slot_bytes=" << slot_bytes << " first_slot_device_bytes=" << first_slot_device_bytes
                  << " free_bytes=" << free_bytes << " status=" << (admitted.rows != 0U ? "admitted" : "declined")
                  << " reason=" << (admitted.rows != 0U || decline.empty() ? "none" : decline) << '\n';
    }

    [[nodiscard]] constexpr unsigned bucket(unsigned live_rows) const noexcept {
        return live_rows >= 2U && live_rows <= rows ? std::bit_ceil(live_rows) : 0U;
    }

    [[nodiscard]] constexpr unsigned lane_bucket(unsigned lanes) const noexcept {
        if (lanes < 2U || lanes > max_lanes) return 0U;
        const auto width = std::bit_ceil(lanes) * lane_rows;
        return width <= rows ? width : 0U;
    }

    [[nodiscard]] constexpr unsigned reserve(unsigned incumbent, unsigned lanes, unsigned window) const noexcept {
        return std::max(incumbent, window > 1U
            ? lane_bucket(std::min(lanes, rows / lane_rows)) : 0U);
    }

    [[nodiscard]] constexpr unsigned limit(unsigned lanes, unsigned offered) const noexcept {
        return rows && lanes > 1U && lanes <= max_lanes ? std::min(rows, offered) : offered;
    }
};

// The speculative round graph is emplaced once and keeps its reply storage.
// Chained (successor) storage follows the configuration: chained live tiles
// or an admitted wide plan. A plain or non-resident first round must not
// leave a later padded round without its chained reply.
struct RoundReplyStorage {
    bool native = false;
    bool chained = false;

    [[nodiscard]] static constexpr RoundReplyStorage resolve(bool chained_tiles, WideVerifyPlan wide,
                                                             bool chain_candidate, bool async_reply) noexcept {
        const bool chained = chained_tiles || wide.rows != 0U || chain_candidate;
        return {chained || async_reply, chained};
    }
};

// Inputs of the padded chained round. Each field is one sub-condition the
// wide submission needs; the first absent one names the fallback.
struct WideRoundInputs {
    bool drafter = false;            // a resident drafter prepared this round
    bool resident = false;           // resident greedy inputs, not host fed
    bool greedy = false;             // not a sampled round
    bool chained_reply = false;      // native reply sized for the chained words
    bool tape_staging = false;       // history tapes admitted and staged
    bool round_admitted = false;     // round graph admitted by the programs
    bool launch_ok = false;          // no earlier resident round launch failure
    bool allocation_ok = false;      // no earlier round allocation failure
    bool chain_plan = false;         // chained tiles or a wide plan
    bool next_lanes = false;         // the drafter prepared successor lanes
};

[[nodiscard]] constexpr const char* wide_round_missing(WideRoundInputs in) noexcept {
    return !in.drafter ? "eager:no-resident-drafter"
        : !in.resident ? "eager:host-fed-inputs"
        : !in.greedy ? "eager:sampled-round"
        : !in.chained_reply ? "eager:chained-reply-storage"
        : !in.tape_staging ? "eager:tape-staging"
        : !in.round_admitted ? "eager:round-graph-not-admitted"
        : !in.launch_ok ? "eager:round-launch-failed"
        : !in.allocation_ok ? "eager:round-allocation-failed"
        : !in.chain_plan ? "eager:no-chain-plan"
        : !in.next_lanes ? "eager:no-successor-lanes"
        : nullptr;
}

// Convolution tapes of the served slots 1.. (slot 0 binds its own). The
// incumbent tapes them under the verify rows lever or a wide verify limit.
// On CUDA every served slot tapes its window whenever slot 0 does, with slot
// 0's rows (one tape offset for every slot; the mixed and wide programs read
// each lane's tape through the slot directory). Without it a partial commit
// on a slot other than 0 restores the checkpoint and replays the kept rows
// serially on the host, one lane after another: at fixed depth almost every
// lane is partial, so the round paid ~15 ms per lane (C8 x256, 392 replays,
// 8.8 s of a 15 s run). The taped rebuild is the slot 0 contract (copies of
// the recorded input rows), so the kept ids are unchanged. HIP keeps the
// incumbent rule (slot bytes and multi-slot window programs unchanged).
struct ServedSlotTapes {
    bool slot_windows = false;     // served verify windows are on
    bool model_tapes = false;      // the model binds served slot tapes
    bool verify_rows = false;      // the verify rows lever is effective
    bool wide_limit = false;       // the verify limit exceeds the window rows
    bool wide_plan = false;        // a wide verify plan is admitted
    unsigned slot0_rows = 0U;      // rows of slot 0's tape
    unsigned slot_rows = 0U;       // rows of each served slot tape
    bool cuda = false;             // the wide plan binds slot tapes on CUDA only
};

[[nodiscard]] constexpr bool served_slot_tapes(ServedSlotTapes in) noexcept {
    const bool incumbent = in.verify_rows || (in.wide_limit && in.slot0_rows != 0U);
    const bool wide = in.cuda && in.wide_plan && in.slot0_rows == in.slot_rows && in.slot_rows >= WideVerifyPlan::lane_rows;
    const bool cuda_windows = in.cuda && in.slot0_rows >= 2U && in.slot0_rows == in.slot_rows;
    return in.slot_windows && in.model_tapes && (incumbent || wide || cuda_windows);
}

// HIP: an admitted wide plan alone binds no served slot tapes.
static_assert(!served_slot_tapes({true, true, false, false, true, 8U, 8U, false}));
static_assert(served_slot_tapes({true, true, false, false, true, 8U, 8U, true}));
// CUDA: served windows tape every slot without the verify rows lever or a wide plan; HIP does not.
static_assert(served_slot_tapes({true, true, false, false, false, 8U, 8U, true}));
static_assert(!served_slot_tapes({true, true, false, false, false, 8U, 8U, false}));
// No slot 0 tape, a row mismatch, served windows off or the model setting off: no slot tapes.
static_assert(!served_slot_tapes({true, true, false, false, false, 0U, 8U, true}));
static_assert(!served_slot_tapes({true, true, false, false, false, 8U, 16U, true}));
static_assert(!served_slot_tapes({false, false, false, false, false, 8U, 8U, true}));
static_assert(!served_slot_tapes({true, false, false, false, false, 8U, 8U, true}));

// Candidate for wide packed serving. The slot reservation is independent of
// the rows executed by one pass.
struct LiveCohortTiles {
    static constexpr unsigned max_rows = 64U;
    static constexpr auto control = "STRIX_SERVE_HIP_LIVE_ROWS";

    bool enabled = false;
    bool chained_spec_round = false;

    [[nodiscard]] static constexpr LiveCohortTiles resolve(profile::Name tier, bool hip, bool wide,
                                                           unsigned capacity, bool requested,
                                                           bool chained_spec = false) noexcept {
        const bool admitted = requested && hip && wide && capacity > 1U && capacity <= max_rows &&
                              (tier == profile::Name::fast || tier == profile::Name::turbo);
        return {admitted, admitted && chained_spec};
    }

    [[nodiscard]] static LiveCohortTiles from_env(profile::Name tier, bool hip, bool wide, unsigned capacity) {
        return resolve(tier, hip, wide, capacity, envcfg::flag(control, false, EnvFlagMatch::exact),
                       envcfg::flag("STRIX_SERVE_CHAINED_SPEC_ROUND", false, EnvFlagMatch::exact));
    }

    [[nodiscard]] static constexpr unsigned ceiling(unsigned rows) noexcept {
        return rows <= 16U ? 16U : rows <= 32U ? 32U : max_rows;
    }

    [[nodiscard]] constexpr unsigned program_rows(unsigned live, unsigned capacity, unsigned incumbent,
                                                  bool classes) const noexcept {
        if (!enabled || incumbent == 0U || live <= 1U || live > max_rows) return incumbent;
        const auto tile = ceiling(live);
        if (classes) return tile <= capacity ? tile : live;
        return std::min(tile, incumbent);
    }

    // A chained round buys within a single physical pass. Leave space for
    // four drafts per lane on average before rounding to a tile.
    [[nodiscard]] constexpr unsigned verify_rows(unsigned live, unsigned offered,
                                                bool can_chain = false) const noexcept {
        if (!enabled || live <= 1U || live > max_rows) return offered;
        return std::min(offered, ceiling(live * (chained_spec_round && can_chain ? 5U : 2U)));
    }

    [[nodiscard]] constexpr bool eager_lane_rows(unsigned rows) const noexcept {
        return rows <= exec::kStepMaskRows || (enabled && rows <= max_rows);
    }
};

[[nodiscard]] constexpr unsigned cohort_window_rows(unsigned slots, unsigned rows_per_slot, unsigned capacity) noexcept {
    const auto limit = std::min(capacity, exec::kCohortTableMaxRows);
    return rows_per_slot != 0U && slots > limit / rows_per_slot ? limit : slots * rows_per_slot;
}

}  // namespace strix::serve
