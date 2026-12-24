#pragma once

#include "strix/cohort_step_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix {

// A cohort window carries the rows of several independent sessions. Each session's rows are one
// segment: consecutive positions over that session's own state and scratch arena. While a
// KnownWindowCohortScope is alive on this thread, the stateless wide launchers (routed expert
// union, HC mixers, router, LM head) admit such rows: every row still passes its own complete R1
// admission against its own resources, and only the single-session cross-row checks (one state
// binding, one scratch arena with a fixed row stride, consecutive positions across all rows) are
// replaced by per-segment ones. Outside a scope every launcher keeps its single-session contract.
inline bool& known_window_cohort_flag() noexcept {
    thread_local bool active = false;
    return active;
}
[[nodiscard]] inline bool known_window_cohort_active() noexcept { return known_window_cohort_flag(); }

// The segmented cohort batch is the default in every tier: served C8 EXACT per-request ids equal the C1 serial ids (allin56
// g30b, 9 requests) at +17 % aggregate. STRIX_COHORT_EXACT_BATCH=0 restores the per-lane schedule.
inline constexpr bool kKnownWindowExactBatchDefault = true;
[[nodiscard]] inline bool known_window_exact_batch_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_EXACT_BATCH", kKnownWindowExactBatchDefault);
    return enabled;
}
// Exact wide dense rows (> 8 rows, Q8_0 without dense A8) for the GDN and shared-expert cohort steps: the FP32 Q8
// wide forms (T = 16 / 32 / 64) keep the R1 arithmetic of every row (tests/hip_q8_rows_projection_tests.hip: rows
// 1..8 and 16/32/64 equal R1 bitwise for the GDN input/output and shared gate+up/down sites), so one pass over the
// cohort's rows gives each row the bits of its own 1..8-row chunk. They run under the exact batch lever and only
// while no lossy weight copy is registered (IU4 / Q6P decode-window copies are read by the 1..8-row forms only, so a
// wide pass would change those rows' weight image). lossy_registration: q6p::q8_copy_count() (BF16 router copies are
// not read by a Q8 form) / iu4 count / tap.
[[nodiscard]] inline bool known_window_exact_wide_rows(bool lossy_registration) {
    return known_window_exact_batch_enabled() && !lossy_registration;
}
// The QSA cohort step of `total` rows in the exact Q8 wide form (no dense A8): up to kQsaMergedVerifyRows (128) rows,
// with input/output projections run in <= 32-row exact Q8 tiles (padded to 4 / 8 / 16 / 32 rows) and part 2 merged
// across the whole cohort via the device descriptor ring. Every row keeps its R1 bits in that form and the pad rows
// read row 0's input and write only a pad sink, so an irregular round (4 + 4 + 2 + 2 = 12 rows, or 17 x 2 = 34 rows)
// gives each row the bits of its own window.
// exact_wide: the exact batch (and, for the planner, no lossy weight copy: known_window_exact_wide_rows).
// Steps of at most 8 rows run through the 1..8-row forms of their owner; dense F16 / trellis have no exact wide form.
[[nodiscard]] inline bool known_window_qsa_irregular_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_QSA_IRREGULAR", false);
    return enabled;
}
// The irregular exact QSA tile alone: a wide QSA cohort step whose total is 9..128 rows and not a multiple of 16
// (mixed 2 / 4 / 8-row windows, a lane clipped by its budget or leaving, or C17..C64 irregular counts) runs through
// the padded 4 / 8 / 16 / 32-row projections and one merged verify part 2, instead of once per owner-width chunk.
// Identity: strix-hip-known-window-tests --qsa-cohort-exact, bit-exact against each session's own window.
// Default ON in every tier; STRIX_COHORT_QSA_IRREGULAR_TILE=0 restores the chunk route for non-multiples of 16.
// STRIX_COHORT_QSA_IRREGULAR (planner step width, MoE combine lone tail) keeps its own schedule and implies the tile.
[[nodiscard]] inline bool known_window_qsa_irregular_tile_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_QSA_IRREGULAR_TILE", true) || known_window_qsa_irregular_enabled();
    return enabled;
}
// Part 2 of an exact QSA cohort tile (> 8 rows, no dense A8) in the merged verify form (hip_qsa_cohort_part2.inc,
// enqueue_qsa_cohort_part2 with verify): one launch per stage for every session of the tile, running the kernels
// and arithmetic each session's own verify window runs (window-v2 score, the verify value/gate shape), instead of
// the merged prelude followed by every stage once per session. It needs the merged prelude (batch_prelude: merged
// part 2 selected for the regime, no pooled/selection witness, no compact QSA inputs, qsa2/qsaseg not switched
// off), the device descriptor ring tables (at most 128 rows, 64 sessions) and no FAST split-K verify form (it has no
// merged form). STRIX_COHORT_QSA2_VERIFY=0 (or STRIX_COHORT_AB_OFF=qsa2v) restores the per-session stages.
struct QsaMergedVerifyInputs {
    bool batch_prelude = false;
    bool enabled = true;
    bool split_k = false;
    std::size_t rows = 0;
    std::size_t sessions = 0;
};
inline constexpr std::size_t kQsaMergedVerifyRows = kCohortOperatorMaxRows;
inline constexpr std::size_t kQsaMergedVerifySessions = kCohortOperatorMaxSessions;
[[nodiscard]] constexpr bool known_window_qsa_merged_verify(const QsaMergedVerifyInputs& in) noexcept {
    return in.batch_prelude && in.enabled && !in.split_k && in.sessions >= 2U && in.sessions <= kQsaMergedVerifySessions &&
        in.rows > 8U && in.rows <= kQsaMergedVerifyRows;
}
[[nodiscard]] inline bool known_window_qsa_merged_verify_enabled() {
    static const bool enabled = envcfg::flag("STRIX_COHORT_QSA2_VERIFY", true);
    return enabled;
}
[[nodiscard]] constexpr bool known_window_qsa_exact_wide(bool exact_wide, bool dense_f16, bool dense_trellis,
                                                         std::size_t total, bool irregular) noexcept {
    return exact_wide && !dense_f16 && !dense_trellis && total > 8U && total <= kQsaMergedVerifyRows &&
        (total % 16U == 0U || irregular);
}

// Part 2 route of one QSA cohort tile (enqueue_qsa_cohort_tile), classified once per tile so a served pass can say
// which branch ran (STRIX_COHORT_WIDE_LOG `cohort call` line: qsa-routes / qsa-pools).
//   merged_verify        exact tile, every stage once for all sessions (known_window_qsa_merged_verify)
//   prelude_per_session  exact tile, merged prelude, then the verify stages once per session
//   per_session          every stage once per session
//   merged_part2         dense A8 / <= 8-row tile, merged part 2 (enqueue_qsa_cohort_part2 without verify)
//   segments             STRIX_COHORT_QSA_SEGMENTS: state-free sub-parts once for all rows, the rest per session
enum class QsaTileRoute : std::uint8_t { merged_verify, prelude_per_session, per_session, merged_part2, segments };
inline constexpr std::size_t kQsaTileRoutes = 5U;
struct QsaTileRouteInputs {
    bool exact = false;          // > 8 rows without dense A8
    bool batch_prelude = false;  // exact: merged prelude admitted
    bool merged_verify = false;  // exact: known_window_qsa_merged_verify
    bool merged_part2 = false;   // not exact: merged part 2 admitted
    bool segments = false;       // not exact: STRIX_COHORT_QSA_SEGMENTS
};
[[nodiscard]] constexpr QsaTileRoute known_window_qsa_tile_route(const QsaTileRouteInputs& in) noexcept {
    if (in.exact)
        return in.batch_prelude && in.merged_verify ? QsaTileRoute::merged_verify :
            in.batch_prelude ? QsaTileRoute::prelude_per_session : QsaTileRoute::per_session;
    return in.merged_part2 ? QsaTileRoute::merged_part2 : in.segments ? QsaTileRoute::segments : QsaTileRoute::per_session;
}
// The automatic merged part 2 (STRIX_COHORT_QSA2_MERGED unset): from three sessions per tile; setting 1 forces it, 0
// turns it off (measured on the dense A8 merged form: -0.7 ms at three sessions, +1.6 ms at two sessions of 4 rows).
[[nodiscard]] constexpr bool known_window_qsa_merge_part2(int setting, std::size_t sessions) noexcept {
    return setting < 0 ? sessions >= 3U : setting == 1;
}
// Session pool eligibility of a tile: committed pool, persistent window pool, or none (per-call scoring).
enum class QsaTilePool : std::uint8_t { committed, window, none };
inline constexpr std::size_t kQsaTilePools = 3U;
// Process counters of the routes and pools since the last read (diagnostic; relaxed, read and reset per cohort call).
struct QsaTileCensus {
    std::array<std::atomic<std::uint32_t>, kQsaTileRoutes> route{};
    std::array<std::atomic<std::uint32_t>, kQsaTilePools> pool{};
};
[[nodiscard]] inline QsaTileCensus& known_window_qsa_tile_census() noexcept {
    static QsaTileCensus census;
    return census;
}
inline void known_window_qsa_tile_census_add(QsaTileRoute route) noexcept {
    known_window_qsa_tile_census().route[static_cast<std::size_t>(route)].fetch_add(1U, std::memory_order_relaxed);
}
inline void known_window_qsa_tile_census_add(QsaTilePool pool) noexcept {
    known_window_qsa_tile_census().pool[static_cast<std::size_t>(pool)].fetch_add(1U, std::memory_order_relaxed);
}
// Read and reset: routes then pools, in enum order.
[[nodiscard]] inline std::array<std::uint32_t, kQsaTileRoutes + kQsaTilePools> known_window_qsa_tile_census_take() noexcept {
    std::array<std::uint32_t, kQsaTileRoutes + kQsaTilePools> out{};
    auto& census = known_window_qsa_tile_census();
    for (std::size_t i = 0; i < kQsaTileRoutes; ++i) out[i] = census.route[i].exchange(0U, std::memory_order_relaxed);
    for (std::size_t i = 0; i < kQsaTilePools; ++i) out[kQsaTileRoutes + i] = census.pool[i].exchange(0U, std::memory_order_relaxed);
    return out;
}

// Served cohort step plan per tier. Every tier takes the owner-width plan (cohort_plan_step_rows): the chunk-shared
// dense families (GDN, shared expert, HC, QSA) run once per owner-width chunk through their 1..8-row forms, every row
// with its R1 bits, instead of once per member at the configured 16-row step. The EXACT pin (a5c1a9e6fb) was set on
// cycle digests, which are schedule-sensitive; the decisive EXACT check is per-request ids == C1 serial ids.
// STRIX_COHORT_EXACT_CONFIGURED_STEP=1 restores the pin on EXACT / quality routes (rollback).
[[nodiscard]] constexpr bool cohort_keep_configured_step(bool fast_or_turbo, bool exact_pin) noexcept {
    return !fast_or_turbo && exact_pin;
}
[[nodiscard]] inline bool cohort_exact_configured_step_requested() {
    static const bool pinned = envcfg::flag("STRIX_COHORT_EXACT_CONFIGURED_STEP", false);
    return pinned;
}

class KnownWindowCohortScope {
public:
    KnownWindowCohortScope() noexcept : previous_(known_window_cohort_flag()) { known_window_cohort_flag() = true; }
    ~KnownWindowCohortScope() { known_window_cohort_flag() = previous_; }
    KnownWindowCohortScope(const KnownWindowCohortScope&) = delete;
    KnownWindowCohortScope& operator=(const KnownWindowCohortScope&) = delete;
private:
    bool previous_;
};

// Row r starts a new session segment: inside a cohort scope, a row whose session state binding
// differs from the previous row's. Row 0 always starts one.
[[nodiscard]] inline bool known_window_segment_start(std::span<const ExecutionDispatchContext> rows, std::size_t r) noexcept {
    if (r == 0) return true;
    return known_window_cohort_active() && rows[r].session_state_memory != rows[r - 1U].session_state_memory;
}
// The single-session position rule (row r at row 0's position + r), per segment in a cohort.
[[nodiscard]] inline bool known_window_row_position_follows(std::span<const ExecutionDispatchContext> rows, std::size_t r) noexcept {
    if (known_window_segment_start(rows, r)) return true;
    return rows[r - 1U].position != UINT64_MAX && rows[r].position == rows[r - 1U].position + 1U;
}

// Execution identities describe individual compiled windows, including their width and arena.
[[nodiscard]] inline bool known_window_row_source_follows(std::span<const ExecutionDispatchContext> rows, std::size_t r) noexcept {
    const auto& row = rows[r];
    const auto& source = rows[known_window_segment_start(rows, r) ? r : r - 1U];
    return row.execution_identity == source.execution_identity && row.resources && row.resources->scratch &&
        source.resources && row.resources->scratch == source.resources->scratch &&
        known_window_row_position_follows(rows, r);
}

// In-process A/B of cohort features (measurement only): with STRIX_COHORT_AB=1 every odd cohort cycle
// (known_window_cohort_cycle(), advanced once per cycle by the cohort scheduler) runs without the features
// listed in STRIX_COHORT_AB_OFF (comma list, e.g. "gdnseg,combine,draft"); timings are kept per parity.
inline std::uint64_t& known_window_cohort_cycle() noexcept {
    thread_local std::uint64_t cycle = 0;
    return cycle;
}
[[nodiscard]] inline bool known_window_cohort_ab() noexcept {
    static const bool on = strix::envcfg::flag("STRIX_COHORT_AB", false);
    return on;
}
// Whether `feature` is in the comma list `list` (STRIX_COHORT_AB_OFF form).
[[nodiscard]] constexpr bool known_window_cohort_listed(std::string_view list, std::string_view feature) noexcept {
    std::size_t at = 0;
    while (at <= list.size()) {
        const auto end = std::min(list.find(',', at), list.size());
        if (list.substr(at, end - at) == feature) return true;
        at = end + 1U;
    }
    return false;
}
// The A/B rule itself: a listed feature is off on odd cycles while the A/B is on.
[[nodiscard]] constexpr bool known_window_cohort_feature_off_at(bool ab, std::uint64_t cycle, std::string_view list,
    std::string_view feature) noexcept {
    return ab && (cycle & 1U) != 0U && known_window_cohort_listed(list, feature);
}
[[nodiscard]] inline bool known_window_cohort_feature_off(std::string_view feature) {
    if (!known_window_cohort_ab() || !(known_window_cohort_cycle() & 1U)) return false;
    static const std::string list = [] { const char* v = ::strix::levers::raw("STRIX_COHORT_AB_OFF"); return std::string(v ? v : ""); }();
    return known_window_cohort_feature_off_at(true, known_window_cohort_cycle(), list, feature);
}

// The routed experts of a cohort tile of one chunk of at most eight rows outside the exact rows profile: true = the
// chunk's primary runs them for every physical row (the R4 / R8 window form), false = the round union runs them
// (HipKnownPrefixWindow cohort_round_union). With `trim`, a chunk that holds padding rows (active < total: plain lanes
// on padded R2 owners, windows shorter than their owner) takes the union, which reads experts for the active rows
// only; the per-row arithmetic is the one the union already runs when the same rows span two chunks. A chunk without
// padding keeps its primary. Served C2 / C4 target-only rounds were 4 / 8 expert rows for 2 / 4 tokens.
[[nodiscard]] constexpr bool cohort_small_union_refused(bool exact, std::uint32_t total, std::size_t chunks,
                                                        std::size_t active, bool trim) noexcept {
    return !exact && total <= 8U && chunks <= 1U && !(trim && active < total);
}
// Default on (EXACT schedule change; the same-build served ids check against the one-request run passed on the
// device); STRIX_COHORT_SMALL_UNION_TRIM=0 keeps the primary's full-width expert launch. In-process A/B name
// `smalltrim`.
[[nodiscard]] inline bool cohort_small_union_trim_enabled() {
    static const bool on = envcfg::flag("STRIX_COHORT_SMALL_UNION_TRIM", true);
    return on && !known_window_cohort_feature_off("smalltrim");
}
// Opt-in, STRIX_COHORT_TAIL_REPAIR=1 (EXACT schedule change, off until its own device check): a budget-tail group of six owner rows
// shares one 8-row primary (cohort_tail_repair, strix/cohort_small_plan.hpp); off keeps its lone chunks. In-process
// A/B name `tailrepair`.
[[nodiscard]] inline bool cohort_tail_repair_enabled() {
    static const bool on = envcfg::flag("STRIX_COHORT_TAIL_REPAIR", false);
    return on && !known_window_cohort_feature_off("tailrepair");
}

// Per-parity wall and tokens of the A/B cycles, printed at exit (one table per process for every cohort route).
struct KnownWindowCohortAbTiming {
    double ms[2]{};
    std::uint64_t cycles[2]{}, tokens[2]{};
    void record(std::uint64_t parity, double elapsed_ms, std::uint64_t emitted) noexcept {
        const auto p = parity & 1U;
        ms[p] += elapsed_ms;
        ++cycles[p];
        tokens[p] += emitted;
    }
    ~KnownWindowCohortAbTiming() {
        for (unsigned p = 0; p < 2U; ++p) if (cycles[p] && ms[p] > 0.0)
            std::fprintf(stderr, "cohort ab %s: %llu cycles x %.3f ms, %.3f tokens/cycle, %.2f tok/s\n", p ? "odd (features off)" : "even",
                static_cast<unsigned long long>(cycles[p]), ms[p] / static_cast<double>(cycles[p]),
                static_cast<double>(tokens[p]) / static_cast<double>(cycles[p]), 1000.0 * static_cast<double>(tokens[p]) / ms[p]);
    }
};
inline KnownWindowCohortAbTiming& known_window_cohort_ab_timing() {
    static KnownWindowCohortAbTiming timing;
    return timing;
}

// One cohort cycle of a split draft / verify / commit route (the shared CohortDecoder backends): begin() at the
// round's first draft or verify (idempotent), end() after its commit. The round runs at the parity of the cycle it
// began on, and end() advances known_window_cohort_cycle(), so consecutive rounds alternate even / odd exactly as
// the legacy hip_mtp_greedy_cohort_cycle does. abandon() closes a discarded round without timing it (the cycle
// still advances, so the alternation never stalls on a parity).
class KnownWindowCohortAbRound {
public:
    void begin() {
        if (open_) return;
        open_ = true;
        parity_ = known_window_cohort_cycle() & 1U;
        start_ = std::chrono::steady_clock::now();
    }
    void end(std::uint64_t emitted) {
        if (!open_) return;
        open_ = false;
        if (known_window_cohort_ab())
            known_window_cohort_ab_timing().record(parity_,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count(), emitted);
        ++known_window_cohort_cycle();
    }
    void abandon() noexcept {
        if (!open_) return;
        open_ = false;
        ++known_window_cohort_cycle();
    }
    [[nodiscard]] bool open() const noexcept { return open_; }
    [[nodiscard]] std::uint64_t parity() const noexcept { return parity_; }

private:
    bool open_ = false;
    std::uint64_t parity_ = 0;
    std::chrono::steady_clock::time_point start_{};
};

// Admission of one cohort member against the cohort's lead (execute_cohort_chunks). Token selection is not an
// admission fact: a member whose window carries mapped greedy-row replies gets its rows' argmax from the LM-head
// step, and a member without them (a head with no multi-row form, e.g. a K-quant head, or STRIX_MTP_GREEDY_ROWS=0)
// selects through its capture's per-row selectors over its own logit rows, as its single window does. Both select
// the same tokens, so both are admitted, in one pass too.
struct KnownWindowCohortMember {
    bool complete = false;        // owner, session and capture are present
    bool idle = false;            // not failed, not in prefill, not executing
    std::size_t tokens = 0;       // the member's input rows
    std::size_t logical_rows = 0; // its window's rows
    std::size_t active_rows = 0;  // 0 = every row
    bool same_model = false;      // stream, execution identity, step count, manifest and weights equal the lead's
    bool greedy_replies = false;  // selection form only, never a refusal
};
[[nodiscard]] constexpr bool known_window_cohort_member_admitted(const KnownWindowCohortMember& m) noexcept {
    return m.complete && m.idle && m.tokens == m.logical_rows && m.active_rows <= m.tokens && m.same_model;
}

// The members whose rows get greedy segments in a cohort LM-head step, in member order: those that carry replies.
// With every member covered the fused head writes them; otherwise the head runs alone and each segment finishes
// after it, and the others select per row from their own logits.
template <class Members, class HasReplies>
[[nodiscard]] std::vector<std::size_t> known_window_cohort_greedy_members(const Members& members, HasReplies has_replies) {
    std::vector<std::size_t> out;
    std::size_t index = 0;
    for (const auto& member : members) {
        if (has_replies(member)) out.push_back(index);
        ++index;
    }
    return out;
}

}  // namespace strix
