#pragma once

// LoopPlan: the run-time layer schedule of a looped (recurrent-depth) model, built from the [loop] section of its
// model specification. One loop range [first, end) runs `passes` times between an unlooped prelude and coda:
//
//   0 .. first-1, (first .. end-1) * passes, end .. layers-1
//
// Weight identity is physical (LayerVisit::physical_layer); persistent state identity is the visit slot
// (state_slot), which depends on the KV / recurrent-state policy. The compile-time core::LoopedLayers delegates every
// index rule here, so a native loop (Inkling 2 Mini: 6..17 x3) and a run-time loop share one definition.
//
// LoopSpec is the model data ([loop] keys, see docs/engine/loop-and-quality.md); LoopPlan is the resolved plan for
// one depth. Header-only and host-only: no HIP/CUDA types; the [loop] parser is strix/core/loop_spec.hpp.
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::core {

struct LayerVisit {
    unsigned physical_layer;
    unsigned pass;
    unsigned logical_layer;
};

// KV rows of the looped range: one row set per pass (native loops), the pass-0 rows shared by every later pass, or
// prefix_window (pass 1+ reads pass 0's KV rows union its own kv_window-token sliding window, retaining only the window;
// state_slots() stays visits()).
enum class LoopKv : std::uint8_t { per_pass, shared_first, prefix_window };
// Core-pass boundary residual mixing rule: restore the saved core entry before each pass > 0 (native Inkling), or
// carry the hidden state forward across passes and apply learned damping gates via on_pass_end (GLM-5.4).
enum class LoopMix : std::uint8_t { restore_entry, damp_gate };
// Recurrent (GDN / KDA) state of the looped range: one state per pass, pass 0 owns it and later passes read a
// snapshot that is restored after the token, or only pass 0 carries recurrent state.
enum class LoopState : std::uint8_t { per_pass, snapshot_restore, pass0_only };
// Exit rule after the last pass: the last pass's hidden state, or h_N + omega * (h_N - h_{N-1}) with RMS match.
enum class LoopExit : std::uint8_t { fixed, extrapolate };

[[nodiscard]] constexpr std::string_view loop_kv_name(LoopKv kv) {
    switch (kv) {
    case LoopKv::per_pass: return "per_pass";
    case LoopKv::shared_first: return "shared_first";
    case LoopKv::prefix_window: return "prefix_window";
    }
    return "per_pass";
}
[[nodiscard]] constexpr std::string_view loop_mix_name(LoopMix mix) {
    switch (mix) {
    case LoopMix::restore_entry: return "restore_entry";
    case LoopMix::damp_gate: return "damp_gate";
    }
    return "restore_entry";
}
[[nodiscard]] constexpr std::string_view loop_state_name(LoopState state) {
    switch (state) {
    case LoopState::per_pass: return "per_pass";
    case LoopState::snapshot_restore: return "snapshot_restore";
    case LoopState::pass0_only: return "pass0_only";
    }
    return "per_pass";
}
[[nodiscard]] constexpr std::string_view loop_exit_name(LoopExit rule) {
    return rule == LoopExit::fixed ? "fixed" : "extrapolate";
}

struct LoopPlan {
    unsigned layers = 0;   // physical layers of the trunk
    unsigned first = 0;    // first looped physical layer
    unsigned end = 0;      // one past the last looped physical layer
    unsigned passes = 1;   // passes over [first, end)
    LoopKv kv = LoopKv::per_pass;
    LoopState state = LoopState::per_pass;
    LoopExit exit = LoopExit::fixed;
    double omega = 0.0;    // extrapolate only
    // Selective exit (--loop-exit on): after core pass k (exit_min_passes <= k < passes, counted from 1) a per-row exit
    // head scores the row; sigmoid(logit) > exit_threshold skips the remaining core passes of that row and feeds the
    // coda from pass k (through the exit bridge of the adapter). 0: off, every row runs every pass (the stock plan).
    double exit_threshold = 0.0;
    unsigned exit_min_passes = 1;
    // Appended at the end so all existing aggregate initializers ({layers, first, end, passes, ...}) stay valid.
    unsigned kv_window = 0;                 // sliding-window length for LoopKv::prefix_window (e.g. 128 for GLM-5.4)
    LoopMix mix = LoopMix::restore_entry;   // core-pass boundary residual mixing rule

    // An unlooped plan of `count` layers (one pass, empty range): the stock schedule.
    [[nodiscard]] static constexpr LoopPlan flat(unsigned count) { return {count, 0, 0, 1}; }

    [[nodiscard]] constexpr bool looped() const { return end > first && passes > 1; }
    [[nodiscard]] constexpr bool valid() const {
        if (layers == 0 || passes == 0) return false;
        if (end == first) return passes == 1;
        return first < end && end <= layers &&
               std::uint64_t{end - first} * passes + layers - (end - first) <= std::numeric_limits<unsigned>::max();
    }
    [[nodiscard]] constexpr bool selective() const { return looped() && exit_threshold > 0.0; }
    // An exit head scores the row after `completed` core passes (1-based); never after the last pass.
    [[nodiscard]] constexpr bool exit_head_after(unsigned completed) const {
        return selective() && completed >= exit_min_passes && completed < passes;
    }
    // sigmoid(logit) > t  <=>  logit > log(t / (1 - t)): the head is compared in logit space (t = 0.5: logit > 0).
    [[nodiscard]] double exit_logit_threshold() const {
        return exit_threshold == 0.5 ? 0.0 : std::log(exit_threshold / (1.0 - exit_threshold));
    }
    [[nodiscard]] bool exits(unsigned completed, double logit) const {
        return exit_head_after(completed) && logit > exit_logit_threshold();
    }
    [[nodiscard]] constexpr unsigned core_width() const { return end - first; }
    [[nodiscard]] constexpr unsigned core_end_visit() const { return first + passes * core_width(); }
    [[nodiscard]] constexpr unsigned visits() const { return core_end_visit() + layers - end; }
    [[nodiscard]] constexpr bool is_core(unsigned layer) const { return layer >= first && layer < end; }

    // The visit at execution position `ordinal` (0 <= ordinal < visits()).
    [[nodiscard]] constexpr LayerVisit visit(unsigned ordinal) const {
        if (ordinal >= visits()) throw std::out_of_range("invalid loop visit ordinal");
        unsigned layer = ordinal;
        unsigned pass = 0;
        if (ordinal >= core_end_visit()) {
            layer = end + ordinal - core_end_visit();
        } else if (ordinal >= first) {
            layer = first + (ordinal - first) % core_width();
            pass = (ordinal - first) / core_width();
        }
        return {layer, pass, ordinal};
    }

    // Persistent state slots of the plan: one per visit with per_pass / prefix_window KV, one per physical layer when
    // every later pass shares the pass-0 rows (shared_first).
    [[nodiscard]] constexpr unsigned state_slots() const {
        return kv == LoopKv::shared_first ? layers : visits();
    }
    // Base slot for extra/MTP persistent state outside the trunk visit schedule.
    // Extra/MTP layers must start at state_slots() (e.g. 106 for per_pass/prefix_window, 78 for shared_first on
    // {78, 26, 54, 2}) so MTP layer 78 never collides with (layer 50, pass 1) in state_slot (78) or
    // (layer 26, pass 1) in trunk_first_slot (78).
    [[nodiscard]] constexpr unsigned mtp_state_slot() const { return state_slots(); }
    // Slot of (layer, pass): visit order with per_pass / prefix_window KV, the physical layer with shared_first.
    [[nodiscard]] constexpr unsigned state_slot(unsigned layer, unsigned pass) const {
        if (layer >= layers || pass >= (is_core(layer) ? passes : 1U))
            throw std::out_of_range("invalid looped layer/pass");
        if (kv == LoopKv::shared_first) return layer;
        if (is_core(layer)) return layer + pass * core_width();
        return layer < first ? layer : layer + (passes - 1U) * core_width();
    }
    // Pass-0 state slot read as the prefix KV cache for a visit (used by LoopKv::prefix_window).
    [[nodiscard]] constexpr unsigned prefix_slot(LayerVisit v) const {
        if (!valid_visit(v)) throw std::out_of_range("invalid loop visit");
        return state_slot(v.physical_layer, 0U);
    }
    // True when `v` retains only a sliding window (kv_window) over its own pass while reading pass 0 as prefix.
    [[nodiscard]] constexpr bool windowed(LayerVisit v) const {
        return kv == LoopKv::prefix_window && is_core(v.physical_layer) && v.pass > 0U;
    }

    // Per-pass storage that keeps an existing physical trunk in place. The coda retains its
    // physical slots and the additional core visits are appended in execution order.
    [[nodiscard]] constexpr unsigned trunk_first_slot(LayerVisit v) const {
        if (!valid_visit(v)) throw std::out_of_range("invalid loop visit");
        if (!v.pass || kv == LoopKv::shared_first) return v.physical_layer;
        return layers + (v.logical_layer - end);
    }

    // A family-supplied physical/pass/logical tuple names a visit of this plan.
    [[nodiscard]] constexpr bool valid_visit(LayerVisit v) const {
        if (v.logical_layer >= visits()) return false;
        const LayerVisit expected = visit(v.logical_layer);
        return expected.physical_layer == v.physical_layer && expected.pass == v.pass;
    }

    [[nodiscard]] std::vector<LayerVisit> schedule() const {
        std::vector<LayerVisit> plan;
        plan.reserve(visits());
        for (unsigned ordinal = 0; ordinal < visits(); ++ordinal) plan.push_back(visit(ordinal));
        return plan;
    }
    // Visits a row executes when it exits after `completed` core passes (completed = passes: the full schedule).
    // The skipped visits keep their slots: logical_layer still names the full-plan visit, so KV / state slots of the
    // coda are those of the full schedule. The engine fills the skipped core slots of that row (see
    // docs/engine/loop-and-quality.md, selective exit).
    [[nodiscard]] std::vector<LayerVisit> schedule_exiting_after(unsigned completed) const {
        if (completed == 0 || completed > passes || (completed < passes && !exit_head_after(completed)))
            throw std::out_of_range("invalid selective-exit pass");
        std::vector<LayerVisit> plan;
        plan.reserve(visits() - (passes - completed) * core_width());
        for (unsigned ordinal = 0; ordinal < visits(); ++ordinal) {
            const LayerVisit v = visit(ordinal);
            if (is_core(v.physical_layer) && ordinal < core_end_visit() && v.pass >= completed) continue;
            plan.push_back(v);
        }
        return plan;
    }

    // The same plan in the [schedule] order syntax of graph::ModelDecl ("0..5, (6..17)*3, 18..23").
    [[nodiscard]] std::string order() const {
        std::string out;
        const auto span = [&out](unsigned a, unsigned b) {
            if (!out.empty()) out += ", ";
            out += std::to_string(a) + ".." + std::to_string(b);
        };
        if (!looped()) { span(0, layers - 1U); return out; }
        if (first > 0) span(0, first - 1U);
        if (!out.empty()) out += ", ";
        out += "(" + std::to_string(first) + ".." + std::to_string(end - 1U) + ")*" + std::to_string(passes);
        if (end < layers) span(end, layers - 1U);
        return out;
    }
};

// The [loop] section of a model specification (data only). Absent: the model cannot loop.
struct LoopSpec {
    bool declared = false;
    unsigned layers = 0;           // dims.layers
    unsigned first = 0, last = 0;  // inclusive physical range
    unsigned passes_native = 1;    // depth the checkpoint was trained with (1: stock model)
    unsigned passes_max = 1;       // largest selectable depth
    unsigned passes_default = 1;   // depth of `--loop auto` under the quality profile
    LoopKv kv = LoopKv::per_pass;
    LoopState state = LoopState::per_pass;
    LoopExit exit = LoopExit::fixed;
    double omega = 0.0;
    std::string adapter;                   // [loop.adapter] file: sidecar beside the checkpoint (empty: none)
    unsigned adapter_trained_passes = 0;   // [loop.adapter] trained_passes (default passes_max)
    double adapter_omega = 0.0;            // [loop.adapter] omega: extrapolation after the last pass (thinking rows)
    unsigned adapter_omega_min_passes = 2; // [loop.adapter] omega_min_passes: omega applies from this depth on
    unsigned adapter_lora_alpha = 0;       // [loop.adapter] lora_alpha: LoRA scale alpha / rank (0: no LoRA declared)
    double exit_threshold = 0.0;           // [loop.exit] threshold: recorded P(exit) cut of the exit heads (0: none)
    unsigned exit_min_passes = 1;          // [loop.exit] min_passes: first pass count with an exit head
    std::string drafter;                   // [loop.drafter] file (empty: the stock drafter)
    std::vector<unsigned> drafter_passes;  // depths the loop drafter is calibrated for

    [[nodiscard]] bool exit_declared() const { return declared && exit_threshold > 0.0; }
    // `selective_exit`: arm the recorded [loop.exit] threshold (refused without one or on an unlooped depth).
    [[nodiscard]] LoopPlan plan(unsigned passes, bool selective_exit) const {
        LoopPlan p = plan(passes);
        if (!selective_exit) return p;
        if (!exit_declared()) throw std::invalid_argument("selective exit: the model declares no [loop.exit] threshold");
        if (!p.looped() || passes <= exit_min_passes)
            throw std::invalid_argument("selective exit needs a looped depth above loop.exit.min_passes");
        p.exit_threshold = exit_threshold;
        p.exit_min_passes = exit_min_passes;
        return p;
    }
    [[nodiscard]] LoopPlan plan(unsigned passes) const {
        if (!declared) {
            if (passes != 1) throw std::invalid_argument("the model declares no [loop] section");
            return LoopPlan::flat(layers);
        }
        if (passes == 0 || passes > passes_max)
            throw std::invalid_argument("loop depth " + std::to_string(passes) + " is outside 1.." +
                                        std::to_string(passes_max) + " (loop.passes_max)");
        LoopPlan p{layers, first, last + 1U, passes, kv, state, exit, omega};
        if (passes == 1) p = LoopPlan::flat(layers);
        return p;
    }
    [[nodiscard]] LoopPlan native() const { return plan(declared ? passes_native : 1U); }
    [[nodiscard]] bool drafter_covers(unsigned passes) const {
        for (const unsigned p : drafter_passes) if (p == passes) return true;
        return false;
    }
    // A changed-depth drafter is a named asset of this specification. A caller may
    // relocate that sidecar, but may not substitute the stock model's prediction head.
    void require_drafter(unsigned passes, std::string_view filename) const {
        if (drafter.empty() || !drafter_covers(passes))
            throw std::invalid_argument("--loop: --mtp FILE needs [loop.drafter] calibration for " +
                                        std::to_string(passes) + " passes");
        if (filename != drafter)
            throw std::invalid_argument("--loop: --mtp FILE must name the calibrated [loop.drafter] file " + drafter);
    }
};

}  // namespace strix::core
