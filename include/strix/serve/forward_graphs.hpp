#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/kv_storage.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::serve {

// Knobs which affect recorded launches must change the epoch after publishing
// the new value. The workspace generation is separate and belongs to its owner.
namespace forward_graph_detail {
inline std::atomic<std::uint64_t> launch_epoch{0U};
}

[[nodiscard]] inline std::uint64_t launch_epoch() noexcept {
    return forward_graph_detail::launch_epoch.load(std::memory_order_acquire);
}

inline void bump_launch_epoch() noexcept {
    (void)forward_graph_detail::launch_epoch.fetch_add(1U, std::memory_order_release);
}

template <class T>
void set_launch_knob(std::atomic<T>& knob, T value) noexcept {
    knob.store(value);
    bump_launch_epoch();
}

// A binding supplies its rows and the optional verify descriptor. Absolute
// positions are dynamic data. State-bank selection, segment boundaries, and
// same-slot adjacency can change the recorded program and belong in the key.
template <std::size_t Capacity>
class SpecLayoutKey {
public:
    template <class Row, class Verify>
    void bind(std::span<const Row> rows, const Verify* verify) {
        const bool segmented = verify && verify->seg && verify->nseg > 1U;
        size_ = segmented ? verify->nseg : (verify ? 1U : rows.size());
        if (size_ > Capacity) throw std::invalid_argument("forward layout exceeds graph capacity");
        if (segmented) {
            for (std::size_t i = 0; i < size_; ++i) {
                const auto& segment = verify->seg[i];
                entries_[i] = {segment.slot, segment.n_rep, segment.cur, segment.row0, segment.n};
            }
        } else if (verify) {
            entries_[0] = {verify->slot, verify->n_rep, verify->cur, 0U, static_cast<unsigned>(rows.size())};
        } else {
            for (std::size_t i = 0; i < size_; ++i) {
                const bool adjacent = i != 0U && rows[i].slot == rows[i - 1U].slot &&
                    rows[i].pos > rows[i - 1U].pos && rows[i].pos - rows[i - 1U].pos == 1U;
                entries_[i] = {rows[i].slot, 0U, 0U, 0U, adjacent ? 1U : 0U};
            }
        }
    }

    [[nodiscard]] bool operator==(const SpecLayoutKey& other) const {
        return size_ == other.size_ && std::equal(entries_.data(), entries_.data() + size_, other.entries_.data());
    }

private:
    struct Entry {
        std::uint32_t slot;
        unsigned replay, bank, first, rows;
        bool operator==(const Entry&) const = default;
    };
    std::array<Entry, Capacity> entries_{};
    std::size_t size_ = 0U;
};

// A binding with batch-dependent arithmetic can use exact physical widths.
[[nodiscard]] constexpr std::uint32_t forward_graph_width(std::uint32_t rows, std::uint32_t capacity,
                                                          bool pad) noexcept {
    return exec::cohort_table_width(rows, capacity, pad ? exec::CohortWidths::classes : exec::CohortWidths::exact);
}

// Gate new captures and automatic adoption of previously opt-in graphs.
[[nodiscard]] inline bool forward_graphs_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_FORWARD_GRAPHS", true, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline bool resolve_forward_graph_opt_in(const char* setting, bool production_default = true) {
    return envcfg::flag(setting, production_default && forward_graphs_enabled(), EnvFlagMatch::exact);
}

// A paged binding can use the same staged descriptor as BF16 once its
// KV layout is admitted for windows. The explicit scalar switch also
// controls callers that request replay for a resident drafter.
[[nodiscard]] inline bool resolve_hip_resident_step_replay(bool resident_requested, kv::Form form,
                                                           bool paged_window_supported = false) {
    const bool automatic = (form == kv::Form::bf16 || paged_window_supported) && forward_graphs_enabled();
    return envcfg::flag("STRIX_DECODE_STEP_REPLAY", resident_requested || automatic);
}

struct ForwardGraphDiagnostics {
    bool route_supported = true;
    bool capturing = false;
    bool profiling = false;
    bool tracing = false;
    bool layer_dump = false;
    bool null_site = false;
    bool route_log = false;
    bool route_tap = false;
    bool workspace_guard = false;
};

[[nodiscard]] inline bool capture_eligible(const ForwardGraphDiagnostics& state) {
    return state.route_supported && !state.capturing && !state.profiling && !state.tracing &&
           !state.layer_dump && !state.null_site && !state.route_log && !state.route_tap &&
           !state.workspace_guard && forward_graphs_enabled();
}

class DecodeGraphStats {
public:
    DecodeGraphStats(std::string_view model, unsigned rank)
        : model_(model), rank_(rank), enabled_(envcfg::flag("STRIX_DECODE_GRAPH_STATS", false)) {}

    void capture(const char* route, unsigned width, unsigned before, unsigned captures) const {
        if (enabled_ && before != captures)
            std::fprintf(stderr, "strix-decode-graph/v1 model=%.*s rank=%u route=%s width=%u captures=%u\n",
                         static_cast<int>(model_.size()), model_.data(), rank_, route, width, captures);
    }

    void pair_capture(bool verify, unsigned width, unsigned messages, unsigned before,
                      unsigned captures, std::uint64_t runs) const {
        if (enabled_ && before != captures)
            std::fprintf(stderr, "strix-decode-graph/v1 model=%.*s rank=%u route=pair-%s width=%u exchanges=%u captures=%u replays=%llu\n",
                         static_cast<int>(model_.size()), model_.data(), rank_, verify ? "verify" : "decode",
                         width, messages, captures, static_cast<unsigned long long>(runs));
    }

    void pair_summary(unsigned captures, std::uint64_t runs) const {
        if (enabled_ && runs != 0U)
            std::fprintf(stderr, "strix-decode-graph/v1 model=%.*s rank=%u route=pair-summary captures=%u replays=%llu\n",
                         static_cast<int>(model_.size()), model_.data(), rank_, captures,
                         static_cast<unsigned long long>(runs));
    }

private:
    std::string_view model_;
    unsigned rank_;
    bool enabled_;
};

[[nodiscard]] inline bool mixed_forward_graphs_enabled(bool enabled_by_default) {
    return resolve_forward_graph_opt_in("STRIX_INKLING_MIXED_PROGRAM", enabled_by_default);
}

[[nodiscard]] inline bool hip_full_step_graph_enabled() {
    static const bool enabled = forward_graphs_enabled() &&
        envcfg::flag("STRIX_HIP_FULL_STEP_GRAPH", false, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/device/runtime.hpp"
#include "strix/exec/width_graph_lru.hpp"

#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if defined(__HIPCC__)
#define STRIX_FORWARD_GRAPH_RT(name) hip##name
#else
#define STRIX_FORWARD_GRAPH_RT(name) cuda##name
#endif

namespace strix::serve {

[[nodiscard]] inline bool stream_recording_forward(device::native::Stream stream) {
    if (!stream) return false;
    STRIX_FORWARD_GRAPH_RT(StreamCaptureStatus) state{};
    device::native::check(STRIX_FORWARD_GRAPH_RT(StreamIsCapturing)(stream, &state), "query forward capture");
    return state != STRIX_FORWARD_GRAPH_RT(StreamCaptureStatusNone);
}

class ForwardGraph {
public:
    using Stream = device::native::Stream;

    ForwardGraph() = default;
    ForwardGraph(const ForwardGraph&) = delete;
    ForwardGraph& operator=(const ForwardGraph&) = delete;
    ForwardGraph(ForwardGraph&& other) noexcept
        : executable_(std::exchange(other.executable_, nullptr)), nodes_(std::exchange(other.nodes_, 0U)),
          route_counter_(std::exchange(other.route_counter_, {})) {}
    ForwardGraph& operator=(ForwardGraph&& other) noexcept {
        if (this != &other) {
            reset();
            executable_ = std::exchange(other.executable_, nullptr);
            nodes_ = std::exchange(other.nodes_, 0U);
            route_counter_ = std::exchange(other.route_counter_, {});
        }
        return *this;
    }
    ~ForwardGraph() { reset(); }

    template <class Work>
    bool record(Stream stream, bool& capturing, Work& work, bool allow_events = false) {
        reset();
        const exec::GraphRecording recording;
        const auto graph = device::native::record_step_graph(stream, capturing, work);
        if (!graph) return false;
        const auto status = install(graph, allow_events);
        (void)STRIX_FORWARD_GRAPH_RT(GraphDestroy)(graph);
        if (status == STRIX_FORWARD_GRAPH_RT(Success)) route_counter_.installed(recording);
        return status == STRIX_FORWARD_GRAPH_RT(Success);
    }

    // Some stateful adapters retain their own recording scope and failure
    // policy. They can install its graph without taking ownership of the raw
    // recording, and use the same validated executable as the lazy cache.
    device::native::Status install(STRIX_FORWARD_GRAPH_RT(Graph_t) graph, bool allow_events = false) noexcept {
        reset();
        std::size_t count = 0U;
        if (!device::native::inspect_raw_step_graph(graph, count, allow_events))
            return STRIX_FORWARD_GRAPH_RT(ErrorInvalidValue);
        const auto status = device::native::instantiate_step_graph(&executable_, graph);
        if (status == STRIX_FORWARD_GRAPH_RT(Success)) nodes_ = count;
        else reset();
        return status;
    }

    void launch(Stream stream) const {
        device::native::check(STRIX_FORWARD_GRAPH_RT(GraphLaunch)(executable_, stream), "launch forward graph");
        route_counter_.launched();
    }

    void reset() noexcept {
        if (executable_) (void)STRIX_FORWARD_GRAPH_RT(GraphExecDestroy)(executable_);
        executable_ = nullptr;
        nodes_ = 0U;
        route_counter_ = {};
    }

    [[nodiscard]] bool installed() const noexcept { return executable_ != nullptr; }
    [[nodiscard]] std::size_t nodes() const noexcept { return nodes_; }

private:
    STRIX_FORWARD_GRAPH_RT(GraphExec_t) executable_{};
    std::size_t nodes_ = 0U;
    exec::GraphRouteCounter route_counter_;
};

// One serial owner per workspace and stream. Stages that share a binding are
// evicted together. The owner retires an in-flight replay before reusing its
// pinned input or captured workspace. Launch failures propagate to the owner.
struct ForwardGraphNoMetadata {};

template <class Key, std::size_t Capacity, class Metadata = ForwardGraphNoMetadata>
class ForwardGraphs {
    struct Stage {
        ForwardGraph graph;
        bool failed = false;
    };

public:
    using Stream = device::native::Stream;

    struct Programs {
        std::unique_ptr<Stage[]> stages;
        [[no_unique_address]] Metadata metadata;
    };

    ForwardGraphs() = default;
    explicit ForwardGraphs(std::size_t stages, bool allow_events = false, std::size_t limit = Capacity)
        : cache_(limit), stages_(stages), allow_events_(allow_events) {}
    void reset_limit(std::size_t limit) noexcept { cache_.reset_limit(limit); }
    ForwardGraphs(const ForwardGraphs&) = delete;
    ForwardGraphs& operator=(const ForwardGraphs&) = delete;
    ForwardGraphs(ForwardGraphs&&) noexcept = default;
    ForwardGraphs& operator=(ForwardGraphs&&) noexcept = default;

    [[nodiscard]] Programs* programs(const Key& key) {
        auto& result = cache_.touch(key);
        if (!result.stages) result.stages.reset(new (std::nothrow) Stage[stages_]);
        return result.stages ? &result : nullptr;
    }

    template <class Work, class Publish>
    bool try_launch(Programs& programs, std::size_t stage, Stream stream, Work&& work, Publish&& publish) {
        return try_launch_on(programs, stage, stream, stream, std::forward<Work>(work),
                             std::forward<Publish>(publish));
    }

    template <class Work, class Publish>
    bool try_launch_on(Programs& programs, std::size_t stage, Stream recording, Stream stream,
                       Work&& work, Publish&& publish) {
        if (stage >= stages_) throw std::out_of_range("forward graph stage");
        auto& program = programs.stages[stage];
        if (program.failed) return false;
        const bool ran = exec::submit_graph(!program.graph.installed(), [&] {
            if (!program.graph.record(recording, capturing_, work, allow_events_)) return false;
            ++instantiations_;
            return true;
        }, publish, [&] {
            program.graph.launch(stream);
        }, [&] {
            program.graph.reset();
            program.failed = true;
        });
        if (ran) ++runs_;
        else (void)STRIX_FORWARD_GRAPH_RT(GetLastError)();
        return ran;
    }

    template <class Work>
    bool try_launch(Programs& programs, std::size_t stage, Stream stream, Work&& work) {
        return try_launch(programs, stage, stream, work, [] { return true; });
    }

    template <class Work>
    bool try_launch(const Key& key, Stream stream, Work&& work) {
        auto* candidate = programs(key);
        return candidate && try_launch(*candidate, 0U, stream, work);
    }

    template <class Work>
    void run(Programs* programs, std::size_t stage, Stream stream, Work&& work) {
        if (!programs || !try_launch(*programs, stage, stream, work)) work();
    }

    template <class Work>
    bool try_launch_on(const Key& key, Stream recording, Stream stream, Work&& work) {
        auto* candidate = programs(key);
        return candidate && try_launch_on(*candidate, 0U, recording, stream, work, [] { return true; });
    }

    template <class Predicate>
    [[nodiscard]] std::size_t nodes(Predicate matches) const noexcept {
        const auto* programs = cache_.most_recent_if(matches);
        return programs && programs->stages ? programs->stages[0].graph.nodes() : 0U;
    }

    bool replay_cached(const Key& key, Stream stream) {
        const auto* programs = cache_.most_recent_if([&](const Key& candidate) { return candidate == key; });
        if (!programs || !programs->stages || !programs->stages[0].graph.installed()) return false;
        programs->stages[0].graph.launch(stream);
        ++runs_;
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return capturing_; }
    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] std::uint64_t runs() const noexcept { return runs_; }
    void clear() noexcept { cache_.clear(); }

private:
    exec::WidthGraphLru<Key, Programs, Capacity> cache_;
    std::size_t stages_ = 1U;
    bool allow_events_ = false;
    bool capturing_ = false;
    unsigned instantiations_ = 0U;
    std::uint64_t runs_ = 0U;
};

// Owned by the same serial forward as its graphs. Allocation is lazy and
// occurs before capture. The addresses and copy extent are fixed in the graph.
template <class Element>
class ForwardGraphInput {
    static_assert(std::is_trivially_copyable_v<Element>);

public:
    explicit ForwardGraphInput(std::size_t capacity = 1U) : capacity_(capacity) {}
    ForwardGraphInput(const ForwardGraphInput&) = delete;
    ForwardGraphInput& operator=(const ForwardGraphInput&) = delete;
    ~ForwardGraphInput() { reset(); }

    void reset() noexcept {
        if (device_) (void)STRIX_FORWARD_GRAPH_RT(Free)(std::exchange(device_, nullptr));
#if defined(__HIPCC__)
        if (staging_) (void)hipHostFree(std::exchange(staging_, nullptr));
#else
        if (staging_) (void)cudaFreeHost(std::exchange(staging_, nullptr));
#endif
    }

    [[nodiscard]] Element* device_data() {
        const auto bytes = capacity_ * sizeof(Element);
        if (!device_) {
            void* address{};
            device::native::check(STRIX_FORWARD_GRAPH_RT(Malloc)(&address, bytes), "allocate forward graph input");
            device_ = static_cast<Element*>(address);
        }
        if (!staging_) {
            void* address{};
#if defined(__HIPCC__)
            device::native::check(hipHostMalloc(&address, bytes), "allocate forward graph staging");
#else
            device::native::check(cudaMallocHost(&address, bytes), "allocate forward graph staging");
#endif
            staging_ = static_cast<Element*>(address);
        }
        return device_;
    }

    [[nodiscard]] Element* staging() const noexcept { return staging_; }

    void enqueue(device::native::Stream stream, std::size_t count) const {
        enqueue_bytes(stream, count * sizeof(Element));
    }

    // A variable-length element (a step block sized by its rows) copies only its live prefix.
    void enqueue_bytes(device::native::Stream stream, std::size_t bytes) const {
        if (bytes > capacity_ * sizeof(Element)) throw std::invalid_argument("forward graph input copy exceeds capacity");
        device::native::copy(device_, staging_, bytes, device::native::host_to_device, stream);
    }

private:
    std::size_t capacity_;
    Element* device_{};
    Element* staging_{};
};

// Fixed descriptor ABIs for drafter and verifier forwards. A prepared key
// binds physical launch constants only; the copy in the executable publishes
// the descriptor and so each replay sees that invocation's frontier and taps.
template <class Descriptor, class Key, std::size_t Capacity>
class DescriptorForwardGraphs {
public:
    template <class Work>
    bool try_launch(device::native::Stream stream, const Key& key, const Descriptor& input,
                    unsigned rows, Work&& work) {
        Descriptor* device = nullptr;
        try {
            device = input_.device_data();
        } catch (const std::exception&) {
            (void)STRIX_FORWARD_GRAPH_RT(GetLastError)();
            return false;
        }
        auto* programs = graphs_.programs(key);
        if (!programs) return false;
        const bool ran = graphs_.try_launch(*programs, 0U, stream, [&] {
            input_.enqueue(stream, 1U);
            work(device);
        }, [&] {
            *input_.staging() = input;
            return true;
        });
        if (ran) submissions_.submitted(graphs_.nodes([&](const Key& candidate) { return candidate == key; }), rows);
        return ran;
    }

    void invalidate() noexcept { graphs_.clear(); }
    [[nodiscard]] unsigned instantiations() const noexcept { return graphs_.instantiations(); }
    [[nodiscard]] const exec::StepGraphSubmissions& submissions() const noexcept { return submissions_; }

private:
    ForwardGraphInput<Descriptor> input_;
    ForwardGraphs<Key, Capacity> graphs_;
    exec::StepGraphSubmissions submissions_;
};

}  // namespace strix::serve

#undef STRIX_FORWARD_GRAPH_RT
#endif
