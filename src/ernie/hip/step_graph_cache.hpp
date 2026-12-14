#pragma once
// ERNIE 5.5 rank step graphs: the executable cache that carries out the capture plan (step_graph_plan.hpp). Host only and
// backend neutral (the HIP backend is step_graph_hip.hpp; tests/ernie_step_graph_cache_tests.cpp drives a fake one).
//
// One rank step (the layers of RankForward::layers / grouped_layers; the embed upload, the seam copies and the head stay
// outside, so no host / socket call is ever inside a capture) runs as:
//   declined plan       -> the incumbent launches (eager), counted per Decline.
//   first sight of a key -> eager once (warm-up: first-use allocations and attribute queries happen outside a capture).
//   key with no exec    -> capture, instantiate, launch                                (route captures + launches)
//   key with an exec    -> capture, hipGraphExecUpdate in place, launch                (route launches + replays)
//   update refused      -> destroy the exec, instantiate the new capture, launch       (route recaptures + captures)
//   capture / instantiate refused -> the key is marked failed, `rewind` restores the host state the capture advanced
//                          (attention frontiers, drafter tap cursors), then the incumbent launches run (eager).
// The per-step arguments (positions, slot caches, row pointers) are host scalars the capture records; they reach the
// executable only through the update, so a launched executable always holds this step's arguments: a stale argument is
// never replayed (a failed update discards the executable before anything launches). EXACT keeps every bit: the same
// kernels with the same arguments in the same stream order as the eager step.
//
// Route counters (strix-route-counters/v1 `graphs`, exec::RouteCounters on the serial owner thread; rank 1 has no owner
// and prints its own receipt): captures = executables instantiated, launches = executables launched, replays = launches
// of an executable launched before (an in-place update), evictions = keys the LRU dropped for room, recaptures = misses
// on a key the LRU dropped before plus updates the runtime refused (both instantiate a key that had an executable).
//
// Prototype step (AGENTS.md "Shared code first"): nothing here is ERNIE specific but the StepKey. It moves to
// include/strix/exec as a keyed update-in-place cache beside exec::WidthGraphLru, with its HIP / CUDA backend beside
// serve::ForwardGraph, in its own PR off main; the host-position routes of other families adopt it next.
#include "ernie/hip/step_graph_plan.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/exec/width_graph_lru.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace strix::ernie::device::graph {

// What one run() did with the step.
enum class Outcome : std::uint8_t { eager, warm, capture, replay, recapture, refused };

struct CacheStats {
    std::uint64_t steps = 0U;            // run() calls
    std::uint64_t eager = 0U;            // steps that ran the incumbent launches (declined, warm-up, failed key, refused)
    std::uint64_t warmups = 0U;          // first sight of a key
    std::uint64_t captures = 0U;         // executables instantiated (fresh keys and recaptures)
    std::uint64_t updates = 0U;          // in-place updates the runtime accepted
    std::uint64_t update_failures = 0U;  // in-place updates the runtime refused (each followed by an instantiation)
    std::uint64_t refusals = 0U;         // captures / instantiations refused (the key then stays eager)
    std::uint64_t launches = 0U;         // executables launched
    std::array<std::uint64_t, static_cast<std::size_t>(Decline::count)> declines{};
};

// Backend:
//   using Graph = ...; using Exec = ...;      value-initialised = none, contextually convertible to bool
//   Graph capture(Work& work)                 stream-capture work(); none when the runtime refused (the work's device
//                                             launches did not run; its host side effects may have)
//   Exec instantiate(Graph) noexcept          none when refused
//   bool update(Exec, Graph) noexcept         true: the executable now holds every parameter of the graph
//   void launch(Exec)                         throws on a launch error (submission uncertain: terminal for the owner)
//   void destroy(Graph) noexcept; void destroy(Exec) noexcept;
template <class Backend>
class StepGraphCache {
    using Exec = typename Backend::Exec;

    struct Entry {
        Entry() noexcept = default;
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;
        ~Entry() {
            if (backend && executable) backend->destroy(executable);
        }
        Backend* backend = nullptr;
        Exec executable{};
        exec::GraphRouteCounter counter;
        bool warm = false;    // ran eagerly once under this key
        bool failed = false;  // a capture or instantiation was refused: the key stays eager
    };

public:
    // enabled: serve::forward_graphs_enabled() (STRIX_SERVE_FORWARD_GRAPHS=0: nothing is captured or launched).
    StepGraphCache(Backend& backend, bool enabled, std::size_t limit = kCohortExecutables) noexcept
        : backend_(backend), enabled_(enabled), cache_(limit) {}
    StepGraphCache(const StepGraphCache&) = delete;
    StepGraphCache& operator=(const StepGraphCache&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    // work(): the step's launches on the backend's stream (run eagerly or recorded). rewind(): restore the host state a
    // refused capture advanced; called only before the eager rerun of a refused step.
    template <class Work, class Rewind>
    Outcome run(const StepPlan& plan, exec::GraphRoute route, Work&& work, Rewind&& rewind) {
        ++stats_.steps;
        if (!enabled_ || !plan.records()) {
            ++stats_.declines[static_cast<std::size_t>(enabled_ ? plan.decline : Decline::disabled)];
            return eager(work, Outcome::eager);
        }
        const exec::GraphRouteScope scope(route);  // evictions / recaptures of touch() are charged to this route
        const auto recaptures = cache_.stats().recaptures;
        auto& entry = cache_.touch(plan.key);
        if (!entry.backend) {  // a new entry: a key this cache evicted for room was warmed already, capture it now
            entry.backend = &backend_;
            entry.warm = cache_.stats().recaptures != recaptures;
        }
        if (entry.failed) return eager(work, Outcome::eager);
        if (!entry.warm) {
            entry.warm = true;
            ++stats_.warmups;
            return eager(work, Outcome::warm);
        }
        auto outcome = Outcome::refused;
        {
            const exec::GraphRecording recording;  // fusion sites of the captured calls describe the executable
            auto graph = backend_.capture(work);
            if (graph) {
                if (entry.executable && backend_.update(entry.executable, graph)) {
                    ++stats_.updates;
                    outcome = Outcome::replay;
                } else {
                    const bool had = static_cast<bool>(entry.executable);
                    if (had) {  // never launch an executable whose arguments the update did not replace
                        backend_.destroy(std::exchange(entry.executable, Exec{}));
                        ++stats_.update_failures;
                        exec::record_graph_recapture();
                    }
                    entry.executable = backend_.instantiate(graph);
                    if (entry.executable) {
                        ++stats_.captures;
                        entry.counter.installed(recording);
                        outcome = had ? Outcome::recapture : Outcome::capture;
                    }
                }
                backend_.destroy(graph);
            }
        }
        if (outcome == Outcome::refused) {
            entry.failed = true;
            ++stats_.refusals;
            rewind();
            return eager(work, Outcome::refused);
        }
        backend_.launch(entry.executable);
        ++stats_.launches;
        entry.counter.launched();  // after the recording scope: a launch inside a recording counts nothing
        return outcome;
    }

    // Invalidation (not pressure): the owner retired every launch first. A later miss is cold.
    void clear() noexcept { cache_.clear(); }

    [[nodiscard]] const CacheStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const exec::WidthGraphLruStats& lru() const noexcept { return cache_.stats(); }
    [[nodiscard]] std::size_t size() const noexcept { return cache_.size(); }
    [[nodiscard]] std::size_t limit() const noexcept { return cache_.limit(); }

private:
    template <class Work>
    Outcome eager(Work& work, Outcome outcome) {
        ++stats_.eager;
        work();
        return outcome;
    }

    Backend& backend_;
    bool enabled_;
    exec::WidthGraphLru<StepKey, Entry, kCohortExecutables> cache_;
    CacheStats stats_{};
};

}  // namespace strix::ernie::device::graph
