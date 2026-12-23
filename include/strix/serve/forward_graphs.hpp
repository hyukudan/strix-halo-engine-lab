#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/kv_storage.hpp"
#include "strix/serve/step_stage_clock.hpp"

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

[[nodiscard]] inline bool retain_forward_graphs() {
    static const bool retain = envcfg::flag("STRIX_SERVE_RETAIN_GRAPHS", false, EnvFlagMatch::exact);
    return retain && forward_graphs_enabled();
}

[[nodiscard]] inline bool resolve_forward_graph_opt_in(const char* setting, bool production_default = true) {
    return envcfg::flag(setting, production_default && forward_graphs_enabled(), EnvFlagMatch::exact);
}

[[nodiscard]] inline bool hip_full_step_graph_requested() {
    static const bool requested = envcfg::flag("STRIX_HIP_FULL_STEP_GRAPH", true, EnvFlagMatch::exact);
    return requested;
}

[[nodiscard]] inline bool hip_full_step_graph_enabled() {
    return hip_full_step_graph_requested() && forward_graphs_enabled();
}

// Keep the decline actionable even with graph tracing off. The live snapshot
// counts later occurrences without printing on every scheduler turn.
class HipFullStepReceipt {
public:
    void decline(const char* route, exec::FullStepDecline reason, unsigned width) {
        if (!hip_full_step_graph_requested()) return;
        exec::record_full_step_decline(reason);
        const auto index = static_cast<std::size_t>(reason);
        if (declines_[index]) return;
        declines_[index] = true;
        std::fprintf(stderr, "strix-decode-graph/v1 route=hip-full-step step=%s width=%u "
                     "effective=0 reason=%s\n", route, width, exec::full_step_decline_names[index]);
    }

    static void capture(const char* route, unsigned width, unsigned rows, std::uint64_t nodes) {
        if (trace())
            std::fprintf(stderr, "strix-decode-graph/v1 route=hip-full-step step=%s width=%u "
                         "rows=%u nodes=%llu effective=1 capture=1\n", route, width, rows,
                         static_cast<unsigned long long>(nodes));
    }

private:
    static bool trace() {
        static const bool enabled = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
        return enabled;
    }

    std::array<bool, static_cast<std::size_t>(exec::FullStepDecline::count)> declines_{};
};

// A paged binding can use the same staged descriptor as BF16 once its
// KV layout is admitted for windows. The explicit scalar switch also
// controls callers that request replay for a resident drafter.
[[nodiscard]] inline bool resolve_hip_resident_step_replay(bool resident_requested, kv::Form form,
                                                           bool paged_window_supported = false) {
    const bool automatic = (form == kv::Form::bf16 || paged_window_supported) && forward_graphs_enabled();
    return envcfg::flag("STRIX_DECODE_STEP_REPLAY", resident_requested || automatic ||
                        (hip_full_step_graph_enabled() && (form == kv::Form::bf16 || paged_window_supported)));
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

// Gate for UMA zero-copy graph input staging on integrated HIP devices.
// Discrete GPUs and CUDA always retain separate pinned host staging + device buffers.
[[nodiscard]] constexpr bool forward_graph_uma_zero_copy_admitted(
    bool hip_backend, bool integrated_device, bool env_enabled) noexcept {
    return hip_backend && integrated_device && env_enabled;
}

[[nodiscard]] inline bool forward_graph_uma_zero_copy_requested() {
    static const bool enabled = envcfg::flag("STRIX_FORWARD_GRAPH_UMA_ZERO_COPY", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/device/runtime.hpp"
#include "strix/exec/width_graph_lru.hpp"

#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__HIPCC__)
#define STRIX_FORWARD_GRAPH_RT(name) hip##name
#else
#define STRIX_FORWARD_GRAPH_RT(name) cuda##name
#endif

namespace strix::serve {

[[nodiscard]] inline bool forward_graph_uma_zero_copy_enabled() {
#if defined(__HIPCC__)
    if (!forward_graph_uma_zero_copy_requested()) return false;
    int device = 0;
    int integrated = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    return forward_graph_uma_zero_copy_admitted(
        true,
        hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device) == hipSuccess && integrated != 0,
        true);
#else
    return false;
#endif
}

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
          route_counter_(std::exchange(other.route_counter_, {})), marks_(std::move(other.marks_)) {}
    ForwardGraph& operator=(ForwardGraph&& other) noexcept {
        if (this != &other) {
            reset();
            executable_ = std::exchange(other.executable_, nullptr);
            nodes_ = std::exchange(other.nodes_, 0U);
            route_counter_ = std::exchange(other.route_counter_, {});
            marks_ = std::move(other.marks_);
        }
        return *this;
    }
    ~ForwardGraph() { reset(); }

    // cause / detail (optional): why a recording was declined. cause is record_step_graph's ("begin-capture",
    // "work-threw", "capture-invalidated", "end-capture"), or "graph-inspection" / "instantiate" for a recorded
    // graph that was not installed. detail is the runtime's status text or the thrown body's text.
    template <class Work>
    bool record(Stream stream, bool& capturing, Work& work, bool allow_events = false,
                const char** cause = nullptr, std::string* detail = nullptr) {
        reset();
        const exec::GraphRecording recording;
        // STRIX_SERVE_STEP_BUDGET_GRAPH: the stage marks of the captured work become event-record nodes (step_stage_clock).
        const bool marking = step_graph_capture_begin();
        STRIX_FORWARD_GRAPH_RT(Graph_t) graph{};
        try {
            graph = device::native::record_step_graph(stream, capturing, work, cause, detail);
        } catch (...) {
            (void)step_graph_capture_end(marking);
            throw;
        }
        auto marks = step_graph_capture_end(marking);
        if (!graph) return false;
        bool inspected = true;
        const auto status = install(graph, allow_events || marks != nullptr, &inspected);
        (void)STRIX_FORWARD_GRAPH_RT(GraphDestroy)(graph);
        if (status == STRIX_FORWARD_GRAPH_RT(Success)) {
            route_counter_.installed(recording);
            marks_ = std::move(marks);
        } else {
            if (cause) *cause = inspected ? "instantiate" : "graph-inspection";
            if (detail && inspected)
                *detail = device::capture_detail_text(STRIX_FORWARD_GRAPH_RT(GetErrorString)(status));
        }
        return status == STRIX_FORWARD_GRAPH_RT(Success);
    }

    // Some stateful adapters retain their own recording scope and failure
    // policy. They can install its graph without taking ownership of the raw
    // recording, and use the same validated executable as the lazy cache.
    device::native::Status install(STRIX_FORWARD_GRAPH_RT(Graph_t) graph, bool allow_events = false,
                                   bool* inspected = nullptr) noexcept {
        reset();
        std::size_t count = 0U;
        if (!device::native::inspect_raw_step_graph(graph, count, allow_events)) {
            if (inspected) *inspected = false;
            return STRIX_FORWARD_GRAPH_RT(ErrorInvalidValue);
        }
        const auto status = device::native::instantiate_step_graph(&executable_, graph);
        if (status == STRIX_FORWARD_GRAPH_RT(Success)) nodes_ = count;
        else reset();
        return status;
    }

    void launch(Stream stream) const {
        step_stage(StepStage::graph, stream);
        std::atomic_thread_fence(std::memory_order_release);
        device::native::check(STRIX_FORWARD_GRAPH_RT(GraphLaunch)(executable_, stream), "launch forward graph");
        if (marks_) step_graph_replayed(marks_);
        step_stage(StepStage::other, stream);  // closes the replay interval
        route_counter_.launched();
    }

    void reset() noexcept {
        if (executable_) (void)STRIX_FORWARD_GRAPH_RT(GraphExecDestroy)(executable_);
        executable_ = nullptr;
        nodes_ = 0U;
        route_counter_ = {};
        marks_.reset();
    }

    [[nodiscard]] bool installed() const noexcept { return executable_ != nullptr; }
    [[nodiscard]] std::size_t nodes() const noexcept { return nodes_; }

private:
    STRIX_FORWARD_GRAPH_RT(GraphExec_t) executable_{};
    std::size_t nodes_ = 0U;
    exec::GraphRouteCounter route_counter_;
    StepGraphMarks marks_;  // in-graph stage marks (STRIX_SERVE_STEP_BUDGET_GRAPH only)
};

// One serial owner per workspace and stream. Stages that share a binding are
// evicted together. The owner retires an in-flight replay before reusing its
// pinned input or captured workspace. Launch failures propagate to the owner.
struct ForwardGraphNoMetadata {};

// The last recording an owner declined. Its key is not retried, so a declined
// recording is otherwise indistinguishable from a route that never tried:
// the owner prints this. count is the number of declined recordings.
struct ForwardGraphRefusal {
    unsigned count = 0U;
    const char* cause = "none";  // ForwardGraph::record's cause, or "input-allocation"
    std::string detail;          // the runtime's status text or the thrown body's text
    bool null_stream = false;    // the recording stream was the legacy default stream
};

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
    void resize_limit(std::size_t limit) noexcept { cache_.resize_limit(limit); }
    ForwardGraphs(const ForwardGraphs&) = delete;
    ForwardGraphs& operator=(const ForwardGraphs&) = delete;
    ForwardGraphs(ForwardGraphs&&) noexcept = default;
    ForwardGraphs& operator=(ForwardGraphs&&) noexcept = default;

    [[nodiscard]] const exec::WidthGraphLruStats& cache_stats() const noexcept { return cache_.stats(); }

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
            const char* cause = "unknown";
            std::string detail;
            if (!program.graph.record(recording, capturing_, work, allow_events_, &cause, &detail)) {
                ++refusal_.count;
                refusal_.cause = cause;
                refusal_.detail = std::move(detail);
                refusal_.null_stream = recording == Stream{};
                return false;
            }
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
        const auto* programs = cache_.find(key);
        if (!programs || !programs->stages || !programs->stages[0].graph.installed()) return false;
        programs->stages[0].graph.launch(stream);
        ++runs_;
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return capturing_; }
    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] std::uint64_t runs() const noexcept { return runs_; }
    [[nodiscard]] const ForwardGraphRefusal& capture_refusal() const noexcept { return refusal_; }
    void clear() noexcept { cache_.clear(); }
    template <class Predicate>
    std::size_t erase_if(Predicate matches) noexcept { return cache_.erase_if(matches); }

private:
    exec::WidthGraphLru<Key, Programs, Capacity> cache_;
    std::size_t stages_ = 1U;
    bool allow_events_ = false;
    bool capturing_ = false;
    unsigned instantiations_ = 0U;
    std::uint64_t runs_ = 0U;
    ForwardGraphRefusal refusal_;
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
#if defined(__HIPCC__)
        if (zero_copy_) {
            device_ = nullptr;
            if (staging_) (void)hipHostFree(std::exchange(staging_, nullptr));
            zero_copy_ = false;
            return;
        }
#endif
        if (device_) (void)STRIX_FORWARD_GRAPH_RT(Free)(std::exchange(device_, nullptr));
#if defined(__HIPCC__)
        if (staging_) (void)hipHostFree(std::exchange(staging_, nullptr));
#else
        if (staging_) (void)cudaFreeHost(std::exchange(staging_, nullptr));
#endif
    }

    // Opt out of UMA zero-copy for owners that mutate device_data() asynchronously on the GPU
    // or overlap host staging with a prior unretired GPU submission on the same stream.
    void disable_zero_copy() noexcept {
        if (zero_copy_) reset();
        allow_zero_copy_ = false;
    }

    [[nodiscard]] bool zero_copy() const noexcept { return zero_copy_; }

    [[nodiscard]] Element* device_data() {
        const auto bytes = capacity_ * sizeof(Element);
#if defined(__HIPCC__)
        if (!device_ && !staging_ && allow_zero_copy_ && forward_graph_uma_zero_copy_enabled()) {
            void* host{};
            device::native::check(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocCoherent),
                                  "allocate UMA zero-copy forward graph input");
            void* mapped{};
            const auto status = hipHostGetDevicePointer(&mapped, host, 0);
            if (status != hipSuccess) {
                (void)hipHostFree(host);
                device::native::check(status, "map UMA zero-copy forward graph input");
            }
            staging_ = static_cast<Element*>(host);
            device_ = static_cast<Element*>(mapped);
            zero_copy_ = true;
            return device_;
        }
#endif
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
        if (zero_copy_) {
            std::atomic_thread_fence(std::memory_order_release);
            return;
        }
        device::native::copy(device_, staging_, bytes, device::native::host_to_device, stream);
    }

private:
    std::size_t capacity_;
    Element* device_{};
    Element* staging_{};
    bool allow_zero_copy_ = true;
    bool zero_copy_ = false;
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
        } catch (const std::exception& error) {
            (void)STRIX_FORWARD_GRAPH_RT(GetLastError)();
            ++refusal_.count;
            refusal_.cause = "input-allocation";
            refusal_.detail = device::capture_detail_text(error.what());
            refusal_.null_stream = stream == device::native::Stream{};
            return false;
        }
        auto* programs = graphs_.programs(key);
        if (!programs) return false;
        const auto refused = graphs_.capture_refusal().count;
        const bool ran = graphs_.try_launch(*programs, 0U, stream, [&] {
            input_.enqueue(stream, 1U);
            work(device);
        }, [&] {
            *input_.staging() = input;
            return true;
        });
        if (ran) submissions_.submitted(graphs_.nodes([&](const Key& candidate) { return candidate == key; }), rows);
        else if (const auto& last = graphs_.capture_refusal(); last.count != refused) {
            const auto count = refusal_.count + 1U;
            refusal_ = last;
            refusal_.count = count;
        }
        return ran;
    }

    void invalidate() noexcept { graphs_.clear(); }
    [[nodiscard]] unsigned instantiations() const noexcept { return graphs_.instantiations(); }
    [[nodiscard]] const exec::StepGraphSubmissions& submissions() const noexcept { return submissions_; }
    // Why try_launch last returned false with a new refusal (a declined recording, or a descriptor input that could
    // not be allocated). A key that was already refused returns false without a new one: count does not grow.
    [[nodiscard]] const ForwardGraphRefusal& capture_refusal() const noexcept { return refusal_; }

private:
    ForwardGraphInput<Descriptor> input_;
    ForwardGraphs<Key, Capacity> graphs_;
    exec::StepGraphSubmissions submissions_;
    ForwardGraphRefusal refusal_;
};

}  // namespace strix::serve

#undef STRIX_FORWARD_GRAPH_RT
#endif
