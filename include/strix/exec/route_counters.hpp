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
    resident_verify, resident_lookahead, resident_preview, count, untracked = count
};
enum class WindowDecline : std::size_t { no_binding, replay_off, row_mismatch, unsupported, unavailable, count };
enum class FusionSite : std::size_t { read_norm, read_norm_queries, scalar_conv_add, lane_conv_add, count };
enum class AdvanceRoute : std::size_t { plain, solo_verify, mixed_verify, count };

struct GraphRouteCounts {
    std::uint64_t captures = 0;
    std::uint64_t launches = 0;
    std::uint64_t replays = 0;
};

using FusionSiteCounts = std::array<std::uint64_t, static_cast<std::size_t>(FusionSite::count)>;

struct RouteCounters {
    std::array<GraphRouteCounts, static_cast<std::size_t>(GraphRoute::count)> graphs{};
    std::uint64_t windows_admitted = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(WindowDecline::count)> window_declines{};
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
}  // namespace route_counter_detail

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

class GraphRouteScope {
public:
    explicit GraphRouteScope(GraphRoute route) noexcept : previous_(std::exchange(route_counter_detail::route, route)) {}
    ~GraphRouteScope() { route_counter_detail::route = previous_; }
    GraphRouteScope(const GraphRouteScope&) = delete;
    GraphRouteScope& operator=(const GraphRouteScope&) = delete;

private:
    GraphRoute previous_;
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
        return owner && route_ != GraphRoute::untracked ? &owner->graphs[static_cast<std::size_t>(route_)] : nullptr;
    }

    FusionSiteCounts sites_{};
    GraphRoute route_ = GraphRoute::untracked;
    mutable bool launched_ = false;
};

}  // namespace strix::exec
