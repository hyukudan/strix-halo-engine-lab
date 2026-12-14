#pragma once

// Router overlap of the tiled prompt schedule (STRIX_QPF2K_ROUTER_OVERLAP=1, default 0; host policy, no device code).
//
// A routed layer's steps are router -> shared expert -> routed experts -> combine. The router and the shared expert
// both read only the layer's MoE input and write different buffers, so the router's launches may run on the owner's
// side stream while the shared expert runs on the owner's stream; the routed experts (the first reader of the routes)
// wait for the router. Kernels, launch arguments and every operand are the serial schedule's: only the stream of the
// router's launches differs, so routes, logits and state are the serial bytes.
//
// This header owns what makes that ordering safe and is host-testable:
//   - admit(): the cases that keep the serial order (lever off, a step observer that reads THIS router step or the
//     route tap reads the router's output on the owner's stream, a live router -> later-step handoff record,
//     persistent state, short blocks). An observer with a step predicate that does not name the router step (the
//     MTP tap: it reads the tap step only) and an empty handoff slot are not dependencies;
//   - Comb / independent(): the two steps' buffers as strided row families, and the proof that no byte one step
//     writes is read or written by the other (the arena may give a later step a buffer an earlier one released,
//     which the serial order allowed);
//   - Ledger: at most one router is outstanding, only its own layer's independent shared-expert step may be
//     enqueued beside it, and every other step (and the end of the block) joins it first.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::prefill_router_overlap {

inline constexpr const char* kEnvironment = "STRIX_QPF2K_ROUTER_OVERLAP";

// `count` intervals [base + t * stride, base + t * stride + bytes), t < count. count 1 ignores stride.
struct Comb {
    std::uintptr_t base = 0;
    std::uint64_t bytes = 0;
    std::uint64_t stride = 0;
    std::uint64_t count = 0;
};

// False for a family whose last byte does not fit the address space or whose rows overlap each other's stride.
[[nodiscard]] constexpr bool valid(const Comb& c) noexcept {
    if (c.count == 0U || c.bytes == 0U) return false;
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    if (c.count == 1U) return c.bytes <= top - c.base;
    if (c.stride == 0U || c.bytes > c.stride) return false;
    if (c.count - 1U > (top - c.base) / c.stride) return false;
    return c.bytes <= top - c.base - (c.count - 1U) * c.stride;
}

// One past the last byte of a valid family.
[[nodiscard]] constexpr std::uint64_t end(const Comb& c) noexcept {
    return c.base + (c.count - 1U) * (c.count == 1U ? 0U : c.stride) + c.bytes;
}

// True only when no interval of `a` shares a byte with an interval of `b`. Conservative: an invalid family, or two
// multi-row families of different strides whose hulls meet, is reported as not disjoint.
[[nodiscard]] constexpr bool disjoint(const Comb& a, const Comb& b) noexcept {
    if (!valid(a) || !valid(b)) return false;
    if (end(a) <= b.base || end(b) <= a.base) return true;
    if (a.count == 1U && b.count == 1U) return false;
    if (a.count != 1U && b.count != 1U && a.stride != b.stride) return false;
    const std::uint64_t stride = a.count != 1U ? a.stride : b.stride;
    if (a.bytes > stride || b.bytes > stride || a.bytes + b.bytes > stride) return false;
    // b.base - a.base modulo the stride: both families as unbounded combs of that stride (a superset of each).
    const std::uint64_t phase = b.base >= a.base ? (b.base - a.base) % stride
                                                 : (stride - (a.base - b.base) % stride) % stride;
    return phase >= a.bytes && phase + b.bytes <= stride;
}

// The buffers of one full-row step. Temporaries are writes.
struct StepExtents {
    std::vector<Comb> reads, writes;
    void clear() noexcept { reads.clear(); writes.clear(); }
    [[nodiscard]] bool empty() const noexcept { return reads.empty() && writes.empty(); }
};

// Neither step writes a byte the other reads or writes. A step with no recorded write is not independent: its
// extents were not captured.
[[nodiscard]] inline bool independent(const StepExtents& router, const StepExtents& shared) noexcept {
    if (router.writes.empty() || shared.writes.empty()) return false;
    const auto clear = [](std::span<const Comb> writes, const StepExtents& other) {
        for (const auto& w : writes) {
            for (const auto& r : other.reads) if (!disjoint(w, r)) return false;
            for (const auto& o : other.writes) if (!disjoint(w, o)) return false;
        }
        return true;
    };
    return clear(router.writes, shared) && clear(shared.writes, router);
}

// The strided family of one buffer of an 8-row-tiled step from three samples: row r of tile 0, of tile 1 and of
// the last tile (the launchers admit every tile one stride apart, or throw). Returns an invalid Comb when the
// samples are not one ascending stride apart.
[[nodiscard]] constexpr Comb tile_comb(std::uintptr_t first, std::uintptr_t second, std::uintptr_t last,
                                       std::uint64_t bytes, std::uint64_t tiles) noexcept {
    if (tiles < 2U || second <= first) return {};
    const std::uint64_t stride = second - first;
    const Comb c{first, bytes, stride, tiles};
    if (!valid(c) || last != first + (tiles - 1U) * stride) return {};
    return c;
}

enum class Decline : unsigned { none, off, observed, tap, gate, state, shape };
inline constexpr std::size_t kDeclines = 7U;

// Whether the block's step observer reads the output of step `i`: an observer without a step predicate reads every
// step (step dumps); one with a predicate reads only the steps it names (the MTP tap observer names the tap step,
// and the runtime already relies on that predicate to fold the steps it does not name).
[[nodiscard]] constexpr bool step_observed(bool observer, bool has_predicate, bool predicate_names_step) noexcept {
    return observer && (!has_predicate || predicate_names_step);
}

// A handoff slot (the router's shared-gate record, its validated-routes record) is only a place a router launch MAY
// publish into; serial and verify-window contexts always carry one and tiled prefill contexts carry none. It is a
// router -> later-step dependency only once something was published: a gate address, or validated route indices.
// Duck-typed (ExecutionSharedGate::gate, ExecutionRouteValidation::indices) so this header stays host-only.
template <typename Gate, typename Validation>
[[nodiscard]] constexpr bool live_handoff(const Gate* gate, const Validation* validation) noexcept {
    return (gate != nullptr && gate->gate != 0U) || (validation != nullptr && validation->indices != 0U);
}

[[nodiscard]] constexpr const char* name(Decline d) noexcept {
    switch (d) {
    case Decline::none: return "none";
    case Decline::off: return "off";
    case Decline::observed: return "step-observer";
    case Decline::tap: return "route-tap";
    case Decline::gate: return "handoff";
    case Decline::state: return "persistent-state";
    case Decline::shape: return "rows";
    }
    return "unknown";
}

struct RouterFacts {
    bool enabled = false;       // the lever
    bool observed = false;      // the step observer reads this router step's output on the owner's stream (step_observed)
    bool tap = false;           // the route tap copies the routes after the launch
    bool handoff = false;       // a live shared-gate / validated-routes record (live_handoff): a router -> later-step dependency
    bool touches_state = false; // the step reads or writes persistent session state
    std::uint64_t rows = 0;     // rows of the full-row launch
};

// The router's full-row launch needs 8-row tiles and at least two of them (moe_route_known_prefill_rows_launch).
[[nodiscard]] constexpr Decline admit(const RouterFacts& f) noexcept {
    if (!f.enabled) return Decline::off;
    if (f.observed) return Decline::observed;
    if (f.tap) return Decline::tap;
    if (f.handoff) return Decline::gate;
    if (f.touches_state) return Decline::state;
    if (f.rows < 16U || f.rows % 8U != 0U) return Decline::shape;
    return Decline::none;
}

enum class Action : unsigned { proceed, join };

// Ordering of the owner's stream against the one outstanding router. The owner calls fork() after it enqueued a
// router on the side stream, before_step() before it enqueues any later step, and complete() at the end of the
// block; on Action::join it makes its stream wait for the router's join event before going on.
class Ledger {
public:
    [[nodiscard]] bool pending() const noexcept { return layer_.has_value(); }
    [[nodiscard]] std::uint32_t layer() const {
        if (!layer_) throw std::logic_error("router overlap: no router is outstanding");
        return *layer_;
    }
    void fork(std::uint32_t layer) {
        if (layer_) throw std::logic_error("router overlap: a router is already outstanding");
        layer_ = layer;
        beside_ = false;
        ++forks_;
    }
    // `shared_expert`: the step is a shared-expert step; `independent`: its buffers were proven independent of the
    // outstanding router's. Only the first such step of the router's own layer runs beside it.
    [[nodiscard]] Action before_step(std::optional<std::uint32_t> step_layer, bool shared_expert, bool independent) {
        if (!layer_) return Action::proceed;
        if (shared_expert && independent && !beside_ && step_layer && *step_layer == *layer_) {
            beside_ = true;
            ++overlapped_;
            return Action::proceed;
        }
        return join();
    }
    [[nodiscard]] Action complete() { return layer_ ? join() : Action::proceed; }
    // Drops the outstanding router of a block that did not finish (the owner drains the side stream itself).
    void reset() noexcept { layer_.reset(); beside_ = false; }
    [[nodiscard]] std::uint64_t forks() const noexcept { return forks_; }
    [[nodiscard]] std::uint64_t overlapped() const noexcept { return overlapped_; }
    [[nodiscard]] std::uint64_t serial_joins() const noexcept { return serial_joins_; }

private:
    Action join() {
        if (!beside_) ++serial_joins_;
        layer_.reset();
        beside_ = false;
        return Action::join;
    }
    std::optional<std::uint32_t> layer_;
    bool beside_ = false;
    std::uint64_t forks_ = 0, overlapped_ = 0, serial_joins_ = 0;
};

}  // namespace strix::prefill_router_overlap
