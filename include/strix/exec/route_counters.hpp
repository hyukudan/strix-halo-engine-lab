#pragma once

#include "strix/env_flags.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace strix::exec {

enum class GraphRoute : std::size_t {
    plain, cohort, cohort_wide, mixed, window, draft, draft_lanes, draft_staged_lanes,
    speculative_round, speculative_target, speculative_continuation, speculative_full_step,
    resident_verify, resident_lookahead, resident_preview, decode_full_step, resident_full_step,
    speculative_host_full_step, count, untracked = count
};
enum class WindowDecline : std::size_t { no_binding, replay_off, row_mismatch, unsupported, unavailable, count };
enum class FullStepDecline : std::size_t {
    forward_graphs_off, route_unavailable, kv_not_replayable, continuation_unavailable, split_pass, binding_mismatch,
    capture_unavailable, history_staging_unavailable, count
};
inline constexpr std::array full_step_decline_names{
    "forward_graphs_off", "route_unavailable", "kv_not_replayable", "continuation_unavailable", "split_pass",
    "binding_mismatch", "capture_unavailable", "history_staging_unavailable"
};
static_assert(full_step_decline_names.size() == static_cast<std::size_t>(FullStepDecline::count));
enum class FusionSite : std::size_t { read_norm, read_norm_queries, scalar_conv_add, lane_conv_add, count };
enum class AdvanceRoute : std::size_t { plain, solo_verify, mixed_verify, count };

struct GraphRouteCounts {
    std::uint64_t captures = 0;
    std::uint64_t launches = 0;
    std::uint64_t replays = 0;
    std::uint64_t pointer_resets = 0;
    // Executable cache pressure: keys dropped to admit another key, and misses on a key the cache
    // dropped before (a capacity-driven re-capture, not a cold one). Charged to the route that touched the cache.
    std::uint64_t evictions = 0;
    std::uint64_t recaptures = 0;
};

using FusionSiteCounts = std::array<std::uint64_t, static_cast<std::size_t>(FusionSite::count)>;

struct RouteCounters {
    std::array<GraphRouteCounts, static_cast<std::size_t>(GraphRoute::count)> graphs{};
    std::uint64_t windows_admitted = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(WindowDecline::count)> window_declines{};
    std::array<std::uint64_t, static_cast<std::size_t>(FullStepDecline::count)> full_step_declines{};
    FusionSiteCounts fusion{};
    std::array<std::uint64_t, static_cast<std::size_t>(AdvanceRoute::count)> advance_used{};
};

[[nodiscard]] inline bool route_counters_enabled() noexcept {
    static const bool enabled = envcfg::flag("STRIX_SERVE_ROUTE_COUNTERS", true, EnvFlagMatch::exact);
    return enabled;
}

namespace route_counter_detail {
// These hooks run on the serial owner thread. The HTTP thread reads a published copy.
inline thread_local RouteCounters* owner = nullptr;
inline thread_local GraphRoute route = GraphRoute::untracked;
inline thread_local FusionSiteCounts* recording = nullptr;
inline thread_local bool* capture_watch = nullptr;
}  // namespace route_counter_detail

// Calibration can discard a capture sample even with route receipts disabled.
class GraphCaptureWatch {
public:
    GraphCaptureWatch() noexcept : previous_(std::exchange(route_counter_detail::capture_watch, &captured_)) {}
    ~GraphCaptureWatch() {
        route_counter_detail::capture_watch = previous_;
        if (previous_ && captured_) *previous_ = true;
    }
    GraphCaptureWatch(const GraphCaptureWatch&) = delete;
    GraphCaptureWatch& operator=(const GraphCaptureWatch&) = delete;
    [[nodiscard]] bool captured() const noexcept { return captured_; }

private:
    bool captured_ = false;
    bool* previous_;
};

class RouteCounterScope {
public:
    explicit RouteCounterScope(RouteCounters* counters) noexcept
        : previous_(std::exchange(route_counter_detail::owner, counters)) {}
    ~RouteCounterScope() { route_counter_detail::owner = previous_; }
    RouteCounterScope(const RouteCounterScope&) = delete;
    RouteCounterScope& operator=(const RouteCounterScope&) = delete;

private:
    RouteCounters* previous_;
};

// Attribute shared executable launches to the caller in scope.
[[nodiscard]] inline GraphRoute current_graph_route() noexcept {
    return route_counter_detail::route;
}

class GraphRouteScope {
public:
    explicit GraphRouteScope(GraphRoute route) noexcept : previous_(std::exchange(route_counter_detail::route, route)) {}
    ~GraphRouteScope() { route_counter_detail::route = previous_; }
    GraphRouteScope(const GraphRouteScope&) = delete;
    GraphRouteScope& operator=(const GraphRouteScope&) = delete;

private:
    GraphRoute previous_;
};

// A serial owner may lend attribution to a worker while blocked in
// submit_and_retire. The worker must finish before the owner resumes.
class BorrowedRouteCounters {
public:
    template<class Work>
    void run(Work&& work) const {
        const RouteCounterScope counts(owner_);
        const GraphRouteScope route(route_);
        struct RestoreWatch {
            bool* previous;
            ~RestoreWatch() { route_counter_detail::capture_watch = previous; }
        } restore{std::exchange(route_counter_detail::capture_watch, watch_)};
        std::forward<Work>(work)();
    }

private:
    RouteCounters* owner_ = route_counter_detail::owner;
    GraphRoute route_ = current_graph_route();
    bool* watch_ = route_counter_detail::capture_watch;
};

inline void record_window_admission() noexcept {
    if (auto* owner = route_counter_detail::owner) ++owner->windows_admitted;
}

inline void record_window_decline(WindowDecline reason) noexcept {
    if (auto* owner = route_counter_detail::owner) ++owner->window_declines[static_cast<std::size_t>(reason)];
}

inline void record_advance_use(AdvanceRoute route) noexcept {
    if (auto* owner = route_counter_detail::owner) ++owner->advance_used[static_cast<std::size_t>(route)];
}

inline void record_full_step_decline(FullStepDecline reason) noexcept {
    if (auto* owner = route_counter_detail::owner) ++owner->full_step_declines[static_cast<std::size_t>(reason)];
}

inline void record_graph_pointer_reset() noexcept {
    auto* owner = route_counter_detail::owner;
    const auto route = current_graph_route();
    if (owner && route != GraphRoute::untracked) ++owner->graphs[static_cast<std::size_t>(route)].pointer_resets;
}

inline void record_graph_eviction() noexcept {
    auto* owner = route_counter_detail::owner;
    const auto route = route_counter_detail::route;
    if (owner && route != GraphRoute::untracked) ++owner->graphs[static_cast<std::size_t>(route)].evictions;
}

inline void record_graph_recapture() noexcept {
    auto* owner = route_counter_detail::owner;
    const auto route = route_counter_detail::route;
    if (owner && route != GraphRoute::untracked) ++owner->graphs[static_cast<std::size_t>(route)].recaptures;
}

inline void record_fusion_site(FusionSite site, std::uint64_t count = 1U) noexcept {
    if (auto* owner = route_counter_detail::owner) {
        auto* recording = route_counter_detail::recording;
        auto& sites = recording ? *recording : owner->fusion;
        sites[static_cast<std::size_t>(site)] += count;
    }
}

// Captured host calls only describe an executable. A failed recording discards
// those counts, and each successful graph launch adds the saved sites once.
class GraphRecording {
public:
    GraphRecording() noexcept : previous_(route_counter_detail::recording) {
        if (auto* watch = route_counter_detail::capture_watch) *watch = true;
        if (route_counter_detail::owner) route_counter_detail::recording = &sites_;
    }
    ~GraphRecording() { route_counter_detail::recording = previous_; }
    GraphRecording(const GraphRecording&) = delete;
    GraphRecording& operator=(const GraphRecording&) = delete;

private:
    friend class GraphRouteCounter;
    FusionSiteCounts sites_{};
    FusionSiteCounts* previous_;
};

class GraphRouteCounter {
public:
    void installed(const GraphRecording& recording) noexcept {
        route_ = route_counter_detail::route;
        sites_ = recording.sites_;
        launched_ = false;
        if (auto* counts = current_counts()) ++counts->captures;
    }

    void launched() const noexcept {
        auto* owner = route_counter_detail::owner;
        if (!owner) return;
        auto* recording = route_counter_detail::recording;
        auto& sites = recording ? *recording : owner->fusion;
        for (std::size_t i = 0; i < sites.size(); ++i) sites[i] += sites_[i];
        if (recording) return;
        if (auto* counts = current_counts()) {
            ++counts->launches;
            if (launched_) ++counts->replays;
        }
        launched_ = true;
    }

private:
    [[nodiscard]] GraphRouteCounts* current_counts() const noexcept {
        auto* owner = route_counter_detail::owner;
        // Shared bindings can replay under another caller. Preserve the recording
        // route for asynchronous launches outside a caller scope.
        const auto active = current_graph_route();
        const auto route = active == GraphRoute::untracked ? route_ : active;
        return owner && route != GraphRoute::untracked ? &owner->graphs[static_cast<std::size_t>(route)] : nullptr;
    }

    FusionSiteCounts sites_{};
    GraphRoute route_ = GraphRoute::untracked;
    mutable bool launched_ = false;
};

}  // namespace strix::exec
