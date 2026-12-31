#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <string>

namespace strix::exec::visit_cut {

// Run-time switches of the visit cut (row_epilogue_plan.hpp, second attachment rule), one resolver for every backend:
//   STRIX_VISIT_CUT=1         the row-local launches of a visit join their neighbours: on a planned program one
//                             launch per cut group that has a fused body, on the resident forward the sites below.
//                             Every fused body runs the separate leaves' inline functions in their launch order, so
//                             the stored bits are those of the split chain (class exact). Default 0: the incumbent
//                             launches. Accept complete boolean spellings.
//   STRIX_PERSISTENT_VISIT=1  a visit's cut groups as phases of one kernel with a grid barrier between phases.
//                             CUDA only, default 0, and chosen only when the measured launch cost is above the
//                             measured barrier cost (STRIX_PERSISTENT_VISIT_LAUNCH_US / _BARRIER_US, microseconds
//                             from the device's own measurement; unset = not measured = never chosen).
inline constexpr const char* kSwitch = "STRIX_VISIT_CUT";
inline constexpr const char* kPersistentSwitch = "STRIX_PERSISTENT_VISIT";
inline constexpr const char* kLaunchCost = "STRIX_PERSISTENT_VISIT_LAUNCH_US";
inline constexpr const char* kBarrierCost = "STRIX_PERSISTENT_VISIT_BARRIER_US";
inline constexpr bool kDefault = false;

struct Resolved {
    bool on = false;
    bool from_env = false;
};

[[nodiscard]] inline Resolved resolve(const char* raw) {
    const int value = envcfg::boolean_value(raw);
    return {value < 0 ? kDefault : value != 0, value >= 0};
}

// Sites of the resident forward the cut binds (a site keeps its split chain when its own admission fails).
enum class Site : std::uint8_t {
    read_norm,    // CUDA: bank readout + layer-input RMS of a pass-0 site, decode rows of any count
    conv_add,     // CUDA: lane post convolution + residual add of a decode cohort
    conv_window,  // tape store + post convolution + history commit (CUDA: + residual add) of a decode window
    attention_tail,  // CUDA: gate + output projection + round + conv_window of a decode window, the projection's launch
    moe_tail,        // grouped combine + conv_window of a decode window, the combine's launch
    moe_plan,        // CUDA: CSR tables + permutations + tile descriptors of a decode window, one launch
    qkv_join,        // CUDA: every q/k/v projection group of a decode window in one grouped rows launch
    expert_prologue,  // CUDA: the expert activation as the row prologue of the down projection's tile
    controller_site,  // CUDA: the q/k/v controller tails of a pass 1-2 window visit as one down + one gate launch
    controller_read,  // CUDA: a pass 1-2 controller's readout inside its down launch (no readout launch)
    norm_join,        // CUDA: the pass-0 layer-input RMS norm as the row prologue of the q/k/v join's tile
    gather_gate_up,   // CUDA: the expert gate-up tile reads the token rows through the plan (no gather launch)
    read_norm_join,   // CUDA, persistent: a pass-0 site's readout + norm and the q/k/v join as two phases of one launch
};

// Admission of one site: the switch, decode (a prefill chunk keeps its own fusions) and rows bound to the body.
[[nodiscard]] constexpr bool admitted(bool enabled, bool prefill, bool bound) noexcept {
    return enabled && !prefill && bound;
}

// A decode window whose rows one thread per channel convolves in order (the one-row decode, row after row).
inline constexpr unsigned kWindowMaxRows = 64U;
[[nodiscard]] constexpr bool window_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kWindowMaxRows; }
// A decode window whose rows one CTA of the rows tile holds (8 * NT rows of sixteen outputs, NT = 1..4): the tail of a
// projection.
inline constexpr unsigned kTailMaxRows = 32U;
[[nodiscard]] constexpr bool tail_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kTailMaxRows; }
// The q/k/v join keeps the one-tile CTA of the separate short projections (rows 2..8).
inline constexpr unsigned kJoinMaxRows = 8U;
[[nodiscard]] constexpr bool join_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kJoinMaxRows; }

// Dense routes of a window's q/k/v projections (serve::ResidentDenseRows resolved for rows 2..8) and whether the
// join may replace their launches: only routes whose separate launches run the rows tile's text (the same K chains,
// warp fold and epilogue per output) are bound, so the joined launch stores their bits.
//   short_rows      automatic route: the ordinary short projection (mma_kernel over MmaArgs)
//   planner_window  packed verify window: the rows planner tile (mma_kernel over MmaGroupArgs, verify domain)
//   other           tensor / wide packed / low-precision routes: another kernel family, never joined
enum class JoinRoute : std::uint8_t { short_rows, planner_window, other };
[[nodiscard]] constexpr bool join_route_admitted(JoinRoute route) noexcept {
    return route == JoinRoute::short_rows || route == JoinRoute::planner_window;
}

// Launches of the two tail segments of a decode window visit (rows >= 2, one sequence), counted on the code paths:
// the split chain (switch off), the conv_window site alone, and the tail sites (attention_tail on CUDA, moe_tail).
//   attention  gate, output projection, round, [tape copy], convolution, history commit, [residual add]
//   MoE        grouped combine, [tape copy], convolution, history commit, residual add
// `add`: the visit adds the residual (it does not start a residual block). `taped`: a staged verify window.
enum class TailLevel : std::uint8_t { split, window, tail };
[[nodiscard]] constexpr unsigned attention_tail_launches(TailLevel level, bool add, bool taped) noexcept {
    if (level == TailLevel::tail) return 1U;
    if (level == TailLevel::window) return 3U + 1U;
    return 3U + (taped ? 1U : 0U) + 2U + (add ? 1U : 0U);
}
[[nodiscard]] constexpr unsigned moe_tail_launches(TailLevel level, bool taped) noexcept {
    if (level == TailLevel::tail) return 1U;
    if (level == TailLevel::window) return 1U + 1U;
    return 1U + (taped ? 1U : 0U) + 2U + 1U;
}
// Plan stage of a grouped MoE visit (moe_core/device_plan.hpp PackedPlan::enqueue: scratch clear, count, scan, scatter;
// then device_grouped materialize) against the one-launch plan of a short window (device_grouped::enqueue_sparse).
inline constexpr unsigned kPlanMaxRows = 8U;  // moe_core::grouped_microscaled::kSparseDecodeRows
[[nodiscard]] constexpr bool plan_rows(std::size_t rows) noexcept { return rows >= 2U && rows <= kPlanMaxRows; }
[[nodiscard]] constexpr unsigned moe_plan_launches(bool site) noexcept { return site ? 1U : 5U; }
// Expert stage of a grouped BF16 MoE visit: gather, gate-up, activation, down; the activation as the down tile's row
// prologue leaves three, the gather as the gate-up tile's row prologue one fewer again.
[[nodiscard]] constexpr unsigned expert_stage_launches(bool prologue, bool gathered = false) noexcept {
    return 4U - (prologue ? 1U : 0U) - (gathered ? 1U : 0U);
}
// Pass-0 attention input of a decode window: the layer-input norm (or the site's readout + norm) and the joined
// q/k/v projections; norm_join and read_norm_join leave one launch.
[[nodiscard]] constexpr unsigned join_input_launches(bool site) noexcept { return site ? 1U : 2U; }
// The q / k / v controllers of a pass 1-2 visit (CUDA, narrow tail): readout, down, gate per controller on the split
// chain; the site keeps the readouts and launches one down and one gate for all of them; with the controller_read
// site the down launch computes the readouts too (no readout launch).
[[nodiscard]] constexpr unsigned controller_site_launches(bool site, unsigned controllers, bool read = false) noexcept {
    if (site && read) return controllers > 1U ? 2U : 2U * controllers;
    return site && controllers > 1U ? controllers + 2U : 3U * controllers;
}
// q/k/v projections of a window: groups of at most four projections per launch on the split chain (local attention
// with one shared input: 6 projections = 2 launches; full attention: query 4, key 2, value 2 = 3 launches); the site
// binds every group to one grouped rows launch (at most eight jobs, each with its own input).
[[nodiscard]] constexpr unsigned qkv_launches(bool site, bool full, bool shared_input) noexcept {
    if (site) return 1U;
    return full || !shared_input ? 3U : 2U;
}
// The persistent visit kernel (STRIX_PERSISTENT_VISIT, CUDA): the attention tail of a pass-0 add visit and the
// MoE-site readout + norm that follows it are two phases of one launch.
[[nodiscard]] constexpr unsigned persistent_segment_launches(bool persistent) noexcept { return persistent ? 1U : 2U; }

// Launches of the segments of ONE decode window visit that the sites govern (the other launches of a visit - glue, KV
// store, attention core, finite check, router, route - are the same at every level), counted on the code paths.
// `level`: the tail sites (TailLevel). The rest are the sites bound on top of the tails.
struct WindowVisit {
    bool pass0 = true;       // pass 0: readout + norm inputs; pass 1-2: controllers
    bool full = false;       // full attention: three inputs (query, key, value), three projection groups
    bool first_layer = false;  // physical layer 0: no readout, the input norm alone
    bool add = true;         // the attention visit adds the residual (it does not start a residual block)
    bool taped = true;       // a staged verify window
};
struct WindowSites {
    TailLevel level = TailLevel::split;
    bool read_norm = false;        // readout + norm of a pass-0 site as one launch
    bool qkv_join = false;
    bool moe_plan = false;
    bool expert_prologue = false;
    bool gather_gate_up = false;
    bool controller_site = false;
    bool controller_read = false;
    bool norm_join = false;        // first layer: the input norm in the join's launch
    bool persistent = false;       // attention tail + MoE readout/norm, and readout/norm + join, as phases
};
[[nodiscard]] constexpr unsigned window_visit_launches(const WindowVisit& visit, const WindowSites& sites) noexcept {
    const unsigned inputs = visit.full ? 3U : 1U;
    unsigned total = 0U;
    // Attention input and q/k/v projections.
    const unsigned qkv = qkv_launches(sites.qkv_join, visit.full, !visit.full && visit.pass0);
    if (!visit.pass0) {
        // Three controllers (query, key, value), each a readout + tail.
        total += controller_site_launches(sites.controller_site, 3U, sites.controller_read) + qkv;
    } else if (visit.first_layer) {
        total += sites.qkv_join && sites.norm_join ? 1U : inputs + qkv;
    } else {
        const unsigned read = sites.read_norm ? 1U : 1U + inputs;  // readout, then one norm per input
        total += sites.qkv_join && sites.read_norm && sites.persistent ? 1U : read + qkv;
    }
    // Attention tail and the MoE input (pass 0: readout + norm; pass 1-2: one controller).
    const unsigned tail = attention_tail_launches(sites.level, visit.add, visit.taped);
    if (visit.pass0) {
        const unsigned moe_read = sites.read_norm ? 1U : 2U;
        const bool phases = sites.level == TailLevel::tail && sites.read_norm && sites.persistent && visit.add;
        total += phases ? 1U : tail + moe_read;
    } else {
        total += tail + controller_site_launches(sites.controller_read, 1U, sites.controller_read);
    }
    // Grouped MoE: plan, expert stage, combine tail.
    total += moe_plan_launches(sites.moe_plan) + expert_stage_launches(sites.expert_prologue, sites.gather_gate_up) +
             moe_tail_launches(sites.level, visit.taped);
    return total;
}

// Resolved once per process (eager execution and graph capture select the same schedule), with its receipt.
inline bool enabled() {
    static const bool on = [] {
        const char* raw = envcfg::lookup_unrecorded(kSwitch);
        const auto resolved = resolve(raw);
        envcfg::record(kSwitch, raw, resolved.on ? "1" : "0");
        std::fprintf(stderr, "strix-visit-cut/v1 state=%s source=%s sites=read_norm,conv_add,conv_window,attention_tail,moe_tail,moe_plan,qkv_join,expert_prologue,controller_site,controller_read,norm_join,gather_gate_up,read_norm_join class=exact\n",
                     resolved.on ? "on" : "off", resolved.from_env ? "env" : "default");
        return resolved.on;
    }();
    return on;
}

// The two expert stage forms that trade a launch for work inside the tile (sites expert_prologue and gather_gate_up):
// both use the decode-form tile, whose CTAs each recompute the prologue of their rows, where the split chain may run
// the narrow tall schedule. Neither is forced by the visit cut: each form is chosen by its own measurement.
//   STRIX_EXPERT_PROLOGUE / STRIX_EXPERT_GATHER = 1   the form, where its site admits
//                                               = 0   the split chain
//                                               unset the form only when both of its costs are measured and the
//                                                     fused stage is cheaper: <switch>_SPLIT_US and <switch>_FUSED_US,
//                                                     microseconds of the expert stage from the device's own
//                                                     measurement (fixture cost cell); not measured = split chain.
enum class FormRequest : std::uint8_t { measured, off, on };
struct FormCost {
    FormRequest request = FormRequest::measured;
    double split_us = 0.0;  // 0: not measured
    double fused_us = 0.0;  // 0: not measured
};
[[nodiscard]] constexpr bool form_chosen(const FormCost& cost) noexcept {
    if (cost.request != FormRequest::measured) return cost.request == FormRequest::on;
    return cost.split_us > 0.0 && cost.fused_us > 0.0 && cost.fused_us < cost.split_us;
}

// FAST class lever moe-route-fold (STRIX_MOE_ROUTE_FOLD=1, default 0; with the expert_prologue form): the route weight
// multiplies the expert activation before its BF16 store and the combine adds the down rows unweighted. It changes
// bits (the BF16 round sees activation x weight), so the EXACT tier never takes it and FAST / TURBO take it only by
// request until its composite gate v2 receipt exists.
inline constexpr const char* kRouteFoldSwitch = "STRIX_MOE_ROUTE_FOLD";
[[nodiscard]] constexpr bool route_fold_admitted(bool requested, bool exact_tier) noexcept {
    return requested && !exact_tier;
}

struct PersistentCost {
    bool requested = false;
    double launch_us = 0.0;   // 0: not measured
    double barrier_us = 0.0;  // 0: not measured
};

[[nodiscard]] inline double parse_cost(const char* raw) noexcept {
    if (!raw || *raw == '\0') return 0.0;
    char* end = nullptr;
    const double value = std::strtod(raw, &end);
    return end != raw && *end == '\0' && value > 0.0 && value < 1.0e6 ? value : 0.0;
}

[[nodiscard]] inline PersistentCost resolve_persistent(const char* request, const char* launch, const char* barrier) {
    return {resolve(request).on, parse_cost(launch), parse_cost(barrier)};
}

// The measured choice: requested, both costs measured, and a launch dearer than a barrier.
[[nodiscard]] constexpr bool persistent_chosen(const PersistentCost& cost) noexcept {
    return cost.requested && cost.barrier_us > 0.0 && cost.launch_us > cost.barrier_us;
}

[[nodiscard]] inline FormCost resolve_form(const char* request, const char* split, const char* fused) {
    const bool on = ::strix::detail::env_flag_matches(request, "1", EnvFlagMatch::exact);
    const bool off = ::strix::detail::env_flag_matches(request, "0", EnvFlagMatch::exact);
    return {on ? FormRequest::on : off ? FormRequest::off : FormRequest::measured, parse_cost(split), parse_cost(fused)};
}

namespace detail {
inline FormCost resolve_form_env(const char* key, const char* split_key, const char* fused_key) {
    const char* request = envcfg::lookup_unrecorded(key);
    const char* split = envcfg::lookup_unrecorded(split_key);
    const char* fused = envcfg::lookup_unrecorded(fused_key);
    const auto resolved = resolve_form(request, split, fused);
    envcfg::record(key, request, resolved.request == FormRequest::on ? "1" :
                                 resolved.request == FormRequest::off ? "0" : "measured");
    envcfg::record(split_key, split, std::to_string(resolved.split_us));
    envcfg::record(fused_key, fused, std::to_string(resolved.fused_us));
    std::fprintf(stderr, "strix-expert-stage-form/v1 switch=%s request=%s split_us=%.3f fused_us=%.3f chosen=%d class=exact\n",
                 key, resolved.request == FormRequest::on ? "on" : resolved.request == FormRequest::off ? "off" : "measured",
                 resolved.split_us, resolved.fused_us, form_chosen(resolved) ? 1 : 0);
    return resolved;
}
}  // namespace detail

inline const FormCost& expert_prologue() {
    static const FormCost cost = detail::resolve_form_env(
        "STRIX_EXPERT_PROLOGUE", "STRIX_EXPERT_PROLOGUE_SPLIT_US", "STRIX_EXPERT_PROLOGUE_FUSED_US");
    return cost;
}
inline const FormCost& expert_gather() {
    static const FormCost cost = detail::resolve_form_env(
        "STRIX_EXPERT_GATHER", "STRIX_EXPERT_GATHER_SPLIT_US", "STRIX_EXPERT_GATHER_FUSED_US");
    return cost;
}

inline bool route_fold_requested() {
    static const bool on = [] {
        const char* raw = envcfg::lookup_unrecorded(kRouteFoldSwitch);
        const bool requested = ::strix::detail::env_flag_matches(raw, "1", EnvFlagMatch::exact);
        envcfg::record(kRouteFoldSwitch, raw, requested ? "1" : "0");
        std::fprintf(stderr, "strix-moe-route-fold/v1 state=%s class=fast gate=v2-receipt-pending\n",
                     requested ? "requested" : "off");
        return requested;
    }();
    return on;
}

inline const PersistentCost& persistent() {
    static const PersistentCost cost = [] {
        const char* request = envcfg::lookup_unrecorded(kPersistentSwitch);
        const char* launch = envcfg::lookup_unrecorded(kLaunchCost);
        const char* barrier = envcfg::lookup_unrecorded(kBarrierCost);
        const auto resolved = resolve_persistent(request, launch, barrier);
        envcfg::record(kPersistentSwitch, request, resolved.requested ? "1" : "0");
        envcfg::record(kLaunchCost, launch, std::to_string(resolved.launch_us));
        envcfg::record(kBarrierCost, barrier, std::to_string(resolved.barrier_us));
        std::fprintf(stderr, "strix-persistent-visit/v1 requested=%d launch_us=%.3f barrier_us=%.3f chosen=%d\n",
                     resolved.requested ? 1 : 0, resolved.launch_us, resolved.barrier_us,
                     persistent_chosen(resolved) ? 1 : 0);
        return resolved;
    }();
    return cost;
}

}  // namespace strix::exec::visit_cut
