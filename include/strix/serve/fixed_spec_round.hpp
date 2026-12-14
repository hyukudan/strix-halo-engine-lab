#pragma once

#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

namespace strix::serve {

// The full-depth speculative round as one served path: every lane drafts K = 7 every round, the cohort verifies
// lanes x 8 rows padded to the wide bucket ladder through one replayed program per bucket, the greedy prefix is
// taken on the device and the successor draft runs in the same chained program. The pieces already exist as
// separate switches; this one switch (exact "1", default OFF) composes them:
//   - the DEFAULT of STRIX_SERVE_WIDE_VERIFY, STRIX_CUDA_FAST_GROUPED_MOE and STRIX_SERVE_SPECULATIVE_REPLAY becomes
//     1 while the round is active (an explicit 0 or 1 of any of them still wins);
//   - the wide round grants the full depth instead of pricing it (no probe, no plain refresh); the startup
//     calibration still runs and prints its per-bucket stage receipts.
// On CUDA the wide verify is admitted only with the resident decode step (grouped MoE, row-split attention, graphs,
// draft) and a fixed tensor head (resident_decoder.hpp bind_wide_verify), so the round also makes these the defaults:
// STRIX_RESIDENT_DECODE_STEP=1 with its W8A8 head off and the model's fixed A16 tensor head (ResidentDecodeStepPlan::
// resolve, `implied`). The serving owner binds the round BEFORE it resolves the step plan.
// The round binds the grouped MoE image at every configured width (ResidentArithmeticPolicy::fixed_round_grouped_regime):
// its wide verify is one grouped pass, so the priced-round crossover (packed at 2-16 lanes) does not apply to it; only an
// explicit STRIX_CUDA_FAST_GROUPED_MOE=0 keeps it off, reason "moe-regime-packed".
// Active only for FAST/TURBO on CUDA. EXACT is never touched (the wide plan is FAST/TURBO by construction).
// HIP declines with a receipt: the priced wide round lost there at C8/C32. The serving owner binds it once at load
// with the backend fact, before any implied switch is read; an unbound process (the command line) is inactive.
// No arithmetic is added: verify rows run the same fixed per-row image as plain decode, so ids do not depend on
// the live width or on the depth.
//
// "1" selects the composition above. "shape" uses the existing wide verifier and requires full-depth live
// lanes. It binds the row-banded tensor head by default and leaves the resident decode step independent.
// Unset, "0" or any other value leaves the fixed round off.
enum class FixedRoundArm : std::uint8_t { off, composed, shape };

[[nodiscard]] constexpr const char* fixed_round_arm_name(FixedRoundArm arm) noexcept {
    return arm == FixedRoundArm::shape ? "shape" : arm == FixedRoundArm::composed ? "composed" : "off";
}

// One lane of a round as the cohort grants it: its physical slot, its draft room (the K it may verify) and whether
// it is still live (a cancelled or finished lane keeps its slot but takes no rows and commits nothing).
struct FixedRoundLane {
    std::uint32_t slot = 0U;
    std::uint32_t room = 0U;
    bool live = true;
};

// The structural facts a fixed shape is captured against: the admitted wide plan rows (the largest program), the
// round's verify budget and physical pass rows (the same numbers resident_round_fits and the depth cap read), and
// whether the resident draft reservation admitted this round's proposals.
struct FixedRoundLimits {
    std::uint32_t plan_rows = 0U;
    std::uint32_t verify_budget = 0U;
    std::uint32_t physical_rows = 0U;
    bool resident_drafts = true;
    bool full_depth = false;
};

// The captured shape of one fixed round: live lanes, their padded rung (the replayed program's lane count, a power
// of two), the program rows (padded lanes x lane_rows), the deepest room and the drafted rows. `reason` names the
// first missing piece; "none" is a whole shape.
struct FixedRoundShape {
    std::uint32_t lanes = 0U;
    std::uint32_t padded_lanes = 0U;
    std::uint32_t rows = 0U;
    std::uint32_t depth = 0U;
    std::uint32_t drafted_rows = 0U;
    const char* reason = "unset";

    [[nodiscard]] constexpr bool valid() const noexcept { return std::string_view(reason) == "none"; }
};

// One live lane's commit of a fixed round: the rows it keeps (the pending input row through the row whose pick ends
// the greedy prefix, 1..room+1) and the anchor of its next round (the pick of the last kept row).
struct FixedRoundCommit {
    std::uint32_t slot = 0U;
    std::uint32_t keep = 0U;
    std::uint32_t anchor = 0U;
    bool operator==(const FixedRoundCommit&) const = default;
};

struct FixedSpecRound {
    static constexpr auto control = "STRIX_SERVE_FIXED_ROUND";
    static constexpr unsigned depth = 7U;
    static constexpr unsigned lane_rows = 1U + depth;
    // The largest program a captured shape can name (exec::kWideVerifyMaxRows, asserted in cohort_pass_limits.hpp).
    static constexpr unsigned max_rows = 512U;

    struct State {
        bool requested = false;
        bool bound = false;
        bool active = false;
        bool hip = false;
        profile::Name tier = profile::Name::standard;
        const char* reason = "unbound";
        FixedRoundArm arm = FixedRoundArm::off;
    };

    // "1" -> composed, "shape" -> shape, anything else (nullptr, "", "0", other words) -> off.
    [[nodiscard]] static constexpr FixedRoundArm parse_arm(const char* value) noexcept {
        if (value == nullptr) return FixedRoundArm::off;
        const std::string_view text(value);
        return text == "1" ? FixedRoundArm::composed : text == "shape" ? FixedRoundArm::shape : FixedRoundArm::off;
    }

    // Capture the fixed shape of a round, or name the first piece that keeps it from being whole. Rules, in order:
    // distinct physical slots among live lanes; each room at most K; two or more live lanes; the padded program fits
    // the admitted plan; every live lane's K + 1 rows fit the verify budget (the cohort's spare rows at full depth);
    // the padded program fits the physical pass rows (the round graph's row storage); the resident draft reservation
    // admitted the proposals; at least one row is drafted. A full-depth plan also checks every live lane's room.
    [[nodiscard]] static constexpr FixedRoundShape capture(std::span<const FixedRoundLane> lanes,
                                                           FixedRoundLimits limits) noexcept {
        FixedRoundShape shape{};
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (!lanes[i].live) continue;
            for (std::size_t j = i + 1U; j < lanes.size(); ++j) {
                if (lanes[j].live && lanes[j].slot == lanes[i].slot) {
                    shape.reason = "duplicate-slot";
                    return shape;
                }
            }
            if (lanes[i].room > depth) {
                shape.reason = "room-above-depth";
                return shape;
            }
            ++shape.lanes;
            shape.depth = std::max(shape.depth, lanes[i].room);
            shape.drafted_rows += lanes[i].room;
        }
        if (shape.lanes < 2U) {
            shape.reason = "single-lane";
            return shape;
        }
        shape.padded_lanes = std::bit_ceil(shape.lanes);
        shape.rows = shape.padded_lanes * lane_rows;
        const auto live_rows = shape.lanes * lane_rows;
        shape.reason = shape.rows > std::min(limits.plan_rows, max_rows) ? "rows-above-plan"
            : live_rows > limits.verify_budget ? "verify-budget-below-shape"
            : shape.rows > limits.physical_rows ? "physical-rows-below-shape"
            : !limits.resident_drafts ? "resident-drafts-refused"
            : shape.drafted_rows == 0U ? "zero-depth"
            : limits.full_depth && shape.drafted_rows != shape.lanes * depth ? "partial-depth" : "none";
        return shape;
    }

    // The shared accept / commit of a captured round (host reference; the device runs the same rule in the round's
    // greedy prefix pass). Lane i of `lanes` owns rows [i * lane_rows, (i + 1) * lane_rows) of `picks` (the target's
    // pick at each verify row) and of `drafts` (row r's proposal is the input of row r + 1); rows past the lane's room
    // and padded lanes are never read. A live lane keeps spec::greedy_verified_rows over its room + 1 rows; a lane
    // that is not live commits nothing. Returns the number of commits written (live lanes), 0 on an invalid shape.
    [[nodiscard]] static std::size_t accept(const FixedRoundShape& shape, std::span<const FixedRoundLane> lanes,
                                            std::span<const std::uint32_t> drafts,
                                            std::span<const std::uint32_t> picks, std::span<FixedRoundCommit> out,
                                            std::span<const std::uint32_t> stops = {}) {
        if (!shape.valid() || lanes.size() > shape.padded_lanes || drafts.size() < std::size_t{shape.rows} ||
            picks.size() < std::size_t{shape.rows} || out.size() < shape.lanes)
            return 0U;
        std::size_t written = 0U;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (!lanes[i].live) continue;
            const auto base = i * lane_rows;
            const auto rows = std::size_t{lanes[i].room} + 1U;
            const auto keep = spec::greedy_verified_rows(drafts.subspan(base, lanes[i].room),
                                                         picks.subspan(base, rows), rows, stops);
            out[written++] = {lanes[i].slot, static_cast<std::uint32_t>(keep), picks[base + keep - 1U]};
        }
        return written;
    }

    // `grouped_regime`: the CUDA FAST MoE regime binds the grouped image at the configured lanes (or it is forced).
    [[nodiscard]] static constexpr State resolve(bool requested, profile::Name tier, bool hip,
                                                 bool grouped_regime = true) noexcept {
        const bool tier_ok = tier == profile::Name::fast || tier == profile::Name::turbo;
        return {requested, true, requested && tier_ok && !hip && grouped_regime, hip, tier,
                !requested ? "unset" : !tier_ok ? "requires-fast-or-turbo" : hip ? "hip-priced-wide-round-slower"
                : !grouped_regime ? "moe-regime-packed" : "none", FixedRoundArm::off};
    }

    // The arm of this process, read once (recorded for the effective config).
    [[nodiscard]] static FixedRoundArm arm() {
        static const FixedRoundArm value = parse_arm(envcfg::text(control));
        return value;
    }

    [[nodiscard]] static bool requested() { return arm() != FixedRoundArm::off; }

    [[nodiscard]] static State& bound_state() noexcept {
        static State state{};
        return state;
    }

    // One receipt line, printed at bind whenever the switch was set (also when declined).
    [[nodiscard]] static std::string receipt(const State& state) {
        std::string out = "strix-fixed-round/v2 state=";
        out += state.active ? "on" : "off";
        out += " reason=";
        out += state.reason;
        out += " backend=";
        out += state.hip ? "hip" : "cuda";
        out += " tier=";
        out += profile::name(state.tier);
        out += " depth=" + std::to_string(depth) + " lane_rows=" + std::to_string(lane_rows);
        out += " implies=";
        if (!state.active) out += "none";
        else if (state.arm == FixedRoundArm::shape)
            out += std::string("wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,") +
                   (state.tier == profile::Name::fast ? "banded-tensor-head-wide-rows" : "banded-tensor-head-default") +
                   " arm=shape control=round-off+implied-explicit";
        else out += "wide-verify,cuda-fast-grouped-moe,draft-replay,full-depth-grant,"
                    "resident-decode-step,fixed-tensor-head";
        return out;
    }

    // One line per captured-shape decision of the shape arm (the caller prints it when the decision changes).
    [[nodiscard]] static std::string shape_receipt(const FixedRoundShape& shape, unsigned width) {
        return "strix-fixed-round-shape/v1 width=" + std::to_string(width) + " lanes=" + std::to_string(shape.lanes) +
               " padded_lanes=" + std::to_string(shape.padded_lanes) + " rows=" + std::to_string(shape.rows) +
               " depth=" + std::to_string(shape.depth) + " drafted_rows=" + std::to_string(shape.drafted_rows) +
               " status=" + (shape.valid() ? "captured" : "narrow") + " reason=" + shape.reason;
    }

    // A named fixed served depth band (FixedServeDepth, STRIX_SERVE_FIXED_DEPTH as a row count: the CUDA TURBO wide
    // program binds 512) already offers every lane of a batched round the depth K against the acceptance trim on the
    // mixed cohort program. When it covers every configured lane (slots x lane_rows rows), the shape arm adds no rows
    // or depth, only a second program for the same round (t63 TURBO wide C8: +3-4 ms per 64-row round), so it defers
    // to the band. `band_rows`: FixedServeDepth::setting_band of the bound setting (0 off, UINT32_MAX = "1", every
    // width, which keeps the trim and so is not a band here).
    [[nodiscard]] static constexpr bool named_band_holds_depth(std::uint32_t band_rows, unsigned slots) noexcept {
        return band_rows != 0U && band_rows != std::numeric_limits<std::uint32_t>::max() &&
               std::uint64_t{slots} * lane_rows <= band_rows;
    }

    // The INT8 head rows the shape arm binds (profile::kCudaTensorHeadAllRows): its wide programs (32..512 rows) need
    // the INT8 band; its narrow passes keep the tier's own head. FAST: "wide" (profile::kCudaTensorHeadWideRows: the
    // BF16 head and its screen serve rows <= 16; t63 FAST C1 lost +0.6 ms draft +0.4 ms verify per round to the
    // unscreened W8A16 pass); TURBO: "wide" too, its default all-rows head form.
    [[nodiscard]] static constexpr const char* head_all_rows_value(profile::Name tier) noexcept {
        (void)tier;
        return "wide";
    }

    static State bind(FixedRoundArm chosen, profile::Name tier, bool hip, std::ostream* out,
                      bool grouped_regime = true, unsigned slots = 2U, std::uint32_t named_band_rows = 0U) {
        auto& state = bound_state();
        state = resolve(chosen != FixedRoundArm::off, tier, hip, grouped_regime);
        if (state.active && chosen == FixedRoundArm::shape && slots < 2U) {
            state.active = false;
            state.reason = "requires-two-slots";
        }
        if (state.active && chosen == FixedRoundArm::shape && named_band_holds_depth(named_band_rows, slots)) {
            state.active = false;
            state.reason = "named-depth-band";
        }
        state.arm = state.active ? chosen : FixedRoundArm::off;
        if (out && state.requested) *out << receipt(state) << '\n';
        return state;
    }

    static State bind(bool requested_now, profile::Name tier, bool hip, std::ostream* out, bool grouped_regime = true) {
        return bind(requested_now ? FixedRoundArm::composed : FixedRoundArm::off, tier, hip, out, grouped_regime);
    }

    static State bind(profile::Name tier, bool hip, std::ostream* out, bool grouped_regime = true,
                      unsigned slots = 2U, std::uint32_t named_band_rows = 0U) {
        return bind(arm(), tier, hip, out, grouped_regime, slots, named_band_rows);
    }

    // Option binding composes load defaults. Only the selected service can admit the actual wide round.
    static void admit_wide_verify(unsigned admitted_rows, std::ostream& out) {
        auto& state = bound_state();
        if (state.active && admitted_rows < 2U * lane_rows) {
            state.active = false;
            state.arm = FixedRoundArm::off;
            state.reason = "wide-verify-unavailable";
        }
        if (state.requested) out << receipt(state) << '\n';
    }

    [[nodiscard]] static bool active() noexcept { return bound_state().active; }
    // The bound shape arm: a padded wide round needs a captured shape (capture() above), else it runs narrow.
    [[nodiscard]] static bool shape_guard() noexcept { return bound_state().arm == FixedRoundArm::shape; }
    // A fixed wide round verifies its whole padded bucket (lanes x lane_rows) every round, so every lane keeps the
    // full depth against the per-lane acceptance trim (the reference rule; FixedServeDepth::bypasses_trim grants a
    // named band the same). Narrow rounds of the same process, and every inactive process, keep the trim.
    [[nodiscard]] static constexpr bool keeps_full_depth(const State& state, bool wide_round) noexcept {
        return wide_round && state.active;
    }
    [[nodiscard]] static bool keeps_full_depth(bool wide_round) noexcept {
        return keeps_full_depth(bound_state(), wide_round);
    }

    // The implied default of a composed switch for a process of this tier.
    [[nodiscard]] static bool implied(profile::Name tier) noexcept {
        const auto& state = bound_state();
        return state.active && state.tier == tier;
    }
};

// A composed boolean switch (exact "0"/"1"): an explicit value wins, unset follows the implied default.
// Both raw readings are cached once, so the answer can follow a later bind without re-reading the environment.
class ImpliedSwitch {
public:
    explicit ImpliedSwitch(const char* name)
        : when_default_off_(envcfg::flag(name, false, EnvFlagMatch::exact)),
          when_default_on_(envcfg::parse_flag(envcfg::lookup_unrecorded(name), true, EnvFlagMatch::exact)) {}

    [[nodiscard]] bool value(bool implied) const noexcept { return implied ? when_default_on_ : when_default_off_; }

private:
    bool when_default_off_;
    bool when_default_on_;
};

} // namespace strix::serve
