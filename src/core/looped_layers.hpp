#pragma once

#include "strix/core/loop_plan.hpp"

#include <array>
#include <stdexcept>

namespace strix::core {

// Weight identity is physical. Persistent state identity is a visit in
// execution order and is independent of the transient residual snapshots.
// Compile-time view of a per-pass LoopPlan: every index rule is LoopPlan's.
template <unsigned Layers, unsigned First, unsigned End, unsigned Passes>
struct LoopedLayers {
    static_assert(First < End && End <= Layers && Passes > 0);
    static constexpr LoopPlan plan{Layers, First, End, Passes};
    static_assert(plan.valid());
    static constexpr unsigned core_width = plan.core_width();
    static constexpr unsigned core_end_visit = plan.core_end_visit();
    static constexpr unsigned visits = plan.visits();

    static constexpr bool is_core(unsigned layer) { return plan.is_core(layer); }

    static constexpr unsigned state_slot(unsigned layer, unsigned pass) { return plan.state_slot(layer, pass); }

    static constexpr std::array<LayerVisit, visits> schedule() {
        std::array<LayerVisit, visits> result{};
        for (unsigned ordinal = 0; ordinal < visits; ++ordinal) result[ordinal] = plan.visit(ordinal);
        return result;
    }

    // Validate a family-supplied physical/pass/logical tuple before addressing
    // persistent storage for the visit.
    static constexpr bool valid_visit(LayerVisit visit) { return plan.valid_visit(visit); }

    // The adapter captures the previous pass before restoring the entry.
    // Persistent state is only addressed by run_layer's visit.
    template <class Adapter>
    static void run(Adapter& adapter) { run(adapter, 0U, visits); }

    // Visits [first, last) in execution order with the same pass hooks: a stage of a layer pipeline cut on visits
    // (strix/pair/layer_pipeline.hpp, the cut key of a looped model is the visit ordinal, not the physical layer). The
    // adapter must hold, before `first`, the transient state the full walk had there (its seam, e.g. the core entry and
    // the previous pass's captures); run(a, 0, k) then run(a, k, visits) issues the same hooks and visits as run(a).
    template <class Adapter>
    static void run(Adapter& adapter, unsigned first, unsigned last) {
        if (first > last || last > visits) throw std::out_of_range("invalid looped visit range");
        constexpr auto order = schedule();
        for (unsigned ordinal = first; ordinal < last; ++ordinal) {
            const LayerVisit visit = order[ordinal];
            if (visit.physical_layer == First) {
                if (visit.pass == 0) {
                    adapter.save_core_entry();
                } else {
                    adapter.capture_previous_pass(visit.pass - 1);
                    adapter.restore_core_entry();
                }
            }
            if constexpr (requires { adapter.on_before_coda(); }) {
                if (plan.looped() && End < Layers && ordinal == core_end_visit) {
                    adapter.on_before_coda();
                }
            }
            adapter.run_layer(visit);
            if constexpr (requires { adapter.on_pass_end(visit.pass); }) {
                if (plan.looped() && ordinal < core_end_visit && visit.physical_layer == End - 1U) {
                    adapter.on_pass_end(visit.pass);
                }
            }
        }
    }
};

// Runtime counterpart of LoopedLayers::run for any valid LoopPlan (per_pass, shared_first, or prefix_window).
// Supports both LoopMix::restore_entry (calling save_core_entry / capture_previous_pass / restore_core_entry when
// provided by the adapter) and LoopMix::damp_gate (skipping restore_core_entry hooks).
// Optional adapter hooks invoked via `if constexpr (requires { ... })`:
//   - adapter.on_pass_end(pass): called after the last physical layer of each core pass (including the final pass).
//   - adapter.on_before_coda(): called once right before the first coda visit when plan.looped() && plan.end < plan.layers.
template <class Adapter>
void run_loop_plan(const LoopPlan& plan, Adapter& adapter, unsigned first, unsigned last) {
    if (!plan.valid()) throw std::invalid_argument("invalid loop plan");
    const unsigned total = plan.visits();
    if (first > last || last > total) throw std::out_of_range("invalid looped visit range");
    const unsigned core_end = plan.core_end_visit();
    const bool is_looped = plan.looped();
    const bool has_coda = is_looped && plan.end < plan.layers;
    for (unsigned ordinal = first; ordinal < last; ++ordinal) {
        const LayerVisit visit = plan.visit(ordinal);
        if (plan.mix == LoopMix::restore_entry && plan.end > plan.first && visit.physical_layer == plan.first) {
            if (visit.pass == 0U) {
                if constexpr (requires { adapter.save_core_entry(); }) {
                    adapter.save_core_entry();
                }
            } else {
                if constexpr (requires { adapter.capture_previous_pass(visit.pass - 1U); }) {
                    adapter.capture_previous_pass(visit.pass - 1U);
                }
                if constexpr (requires { adapter.restore_core_entry(); }) {
                    adapter.restore_core_entry();
                }
            }
        }
        if constexpr (requires { adapter.on_before_coda(); }) {
            if (has_coda && ordinal == core_end) {
                adapter.on_before_coda();
            }
        }
        adapter.run_layer(visit);
        if constexpr (requires { adapter.on_pass_end(visit.pass); }) {
            if (is_looped && ordinal < core_end && visit.physical_layer == plan.end - 1U) {
                adapter.on_pass_end(visit.pass);
            }
        }
    }
}

template <class Adapter>
void run_loop_plan(const LoopPlan& plan, Adapter& adapter) {
    if (!plan.valid()) throw std::invalid_argument("invalid loop plan");
    run_loop_plan(plan, adapter, 0U, plan.visits());
}

}  // namespace strix::core
