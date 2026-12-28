#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#if defined(__HIPCC__)
#include "strix/hip_check.hpp"
#if defined(__linux__)
#include "strix/host_memory.hpp"
#endif
#define STRIX_DEVICE_RT(name) hip##name
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#define STRIX_DEVICE_RT(name) cuda##name
#endif

#include <array>
#include <exception>
#include <chrono>
#include <cstddef>
#include <utility>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include "strix/device/graph_inspection.hpp"
#include "strix/device/memory_budget.hpp"
#include "strix/device/capture_detail.hpp"
#include "strix/exec/graph_submission.hpp"
#include "strix/exec/route_counters.hpp"

#include "strix/device_allocation_error.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#endif

#include "strix/cuda/arch/native_images.hpp"
#include "strix/device/declaration.hpp"
#include "strix/session/step_replay.hpp"

#include <optional>
#include <string_view>

namespace strix::device {

struct Capabilities {
    int major = 0, minor = 0;  // compute capability; zero when unavailable
    bool pdl = false, clusters = false;
    // Unspecified images describe a host catalogue inquiry. A runtime query always
    // provides the module manifest, including an empty one for an unsupported build.
    std::optional<cuda::arch::ModuleImages> module{};
    std::string_view hip_arch{};
    unsigned wave_size = 0;
};

// Non-owning runtime binding of an already resolved descriptor. No enumeration or device selection.
// The descriptor must outlive this binding; a backend supplies the ordinal capability query.
struct Runtime {
    const Descriptor& descriptor;
    Vendor vendor;
    std::string_view arch;
    int ordinal;
    using Query = Capabilities (*)(int) noexcept;
    Query query;

    Runtime(const Descriptor& device, int ordinal_, Query query_) noexcept
        : descriptor(device), vendor(device.vendor), arch(device.arch), ordinal(ordinal_), query(query_) {}
    [[nodiscard]] Capabilities capabilities() const noexcept { return query ? query(ordinal) : Capabilities{}; }
};

}  // namespace strix::device


// Native buffer and stream ownership for the compiled accelerator backend.
#if defined(__HIPCC__) || defined(__CUDACC__)
namespace strix::device::native {

using Status = STRIX_DEVICE_RT(Error_t);
inline constexpr Status success = STRIX_DEVICE_RT(Success);
inline constexpr Status invalid_value = STRIX_DEVICE_RT(ErrorInvalidValue);
using Stream = STRIX_DEVICE_RT(Stream_t);
using CopyKind = STRIX_DEVICE_RT(MemcpyKind);
inline constexpr auto host_to_device = STRIX_DEVICE_RT(MemcpyHostToDevice);
inline constexpr auto device_to_host = STRIX_DEVICE_RT(MemcpyDeviceToHost);
inline constexpr auto device_to_device = STRIX_DEVICE_RT(MemcpyDeviceToDevice);

inline void check(Status status, const char* operation) {
#if defined(__HIPCC__)
    hip_check(status, operation);
#else
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
#endif
}

// The status of a DEVICE-memory allocation (Buffer and the row-dependent buffers). Only here is an out-of-memory
// status typed as DeviceAllocationError; check() keeps every other operation generic (pinned host staging included).
// The refused call also recorded its status in the runtime's last-error slot; the exception now carries it, so the slot
// is read back to success here: a caller that recovers (a retry with smaller buffers) must not find the old refusal in
// its next launch check.
inline void check_device_allocation(Status status, const char* operation) {
    if (status == STRIX_DEVICE_RT(Success)) return;
    static_cast<void>(STRIX_DEVICE_RT(GetLastError)());
#if defined(__HIPCC__)
    const bool out_of_memory = status == hipErrorOutOfMemory;
#else
    const bool out_of_memory = status == cudaErrorMemoryAllocation;
#endif
    throw_runtime_failure(std::string(operation) + ": " + STRIX_DEVICE_RT(GetErrorString)(status), static_cast<int>(status),
                          out_of_memory, RuntimeOperation::device_allocation);
}

inline Status take_last_error() noexcept { return STRIX_DEVICE_RT(GetLastError)(); }

inline int current_device() {
    int device{};
    check(STRIX_DEVICE_RT(GetDevice)(&device), "get device");
    return device;
}

inline void select(int device) { check(STRIX_DEVICE_RT(SetDevice)(device), "set device"); }

using MemoryInfo = MemoryBudgetSnapshot;

inline MemoryInfo memory_info() {
    std::size_t free = 0U, total = 0U;
    check(STRIX_DEVICE_RT(MemGetInfo)(&free, &total), "read free device memory");
#if defined(__HIPCC__) && defined(__linux__)
    // Host-clamped free memory belongs to the lazy KV budget; OFF reads the native figure as before.
    int integrated = 0;
    if (served_kv_lazy())
        check(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, current_device()),
              "query integrated device");
    if (integrated != 0) {
        const auto host = host_memory::read_meminfo();
        if (host.ok)
            return memory_budget_snapshot(free, total, static_cast<std::size_t>(std::min<std::uint64_t>(
                host.available, std::numeric_limits<std::size_t>::max())));
    }
#endif
    return memory_budget_snapshot(free, total);
}

// The backend fact the lazy resident KV default reads: true only on HIP/Linux for an integrated gfx1151 device
// (the KV lives in host memory and memory_info() clamps to it). CUDA, discrete HIP and other HIP archs: false.
inline bool served_kv_hip_integrated_device() {
#if defined(__HIPCC__) && defined(__linux__)
    const int device = current_device();
    int integrated = 0;
    check(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device), "query integrated device");
    if (integrated == 0) return false;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device), "read device properties");
    const std::string_view arch(prop.gcnArchName);
    return arch.substr(0, arch.find(':')) == "gfx1151";
#else
    return false;
#endif
}

// Serve load entry: bind the current device's fact and print the one receipt line (value and origin).
inline ServedKvLazy bind_served_kv_lazy(std::ostream& receipt) {
    return device::bind_served_kv_lazy(served_kv_hip_integrated_device(), receipt);
}

// Optional host-side work accounting for a serial submission scope. The time
// inside MemcpyAsync includes any implicit blocking done by the runtime.
struct TransferStats {
    using Clock = std::chrono::steady_clock;
    enum Direction : unsigned { upload, download, local, other, directions };
    struct Copies {
        std::size_t calls{};
        std::size_t bytes{};
        Clock::duration host_time{};
    };
    std::array<Copies, directions> copies{};
    std::size_t waits{};
    Clock::duration wait_time{};
};

namespace transfer_detail {
inline thread_local TransferStats* current{};
}

class TransferScope {
public:
    explicit TransferScope(TransferStats* stats) noexcept
        : previous_(std::exchange(transfer_detail::current, stats)) {}
    ~TransferScope() { transfer_detail::current = previous_; }
    TransferScope(const TransferScope&) = delete;
    TransferScope& operator=(const TransferScope&) = delete;
private:
    TransferStats* previous_;
};

class TransferWait {
public:
    TransferWait() noexcept : stats_(transfer_detail::current) {
        if (stats_) start_ = TransferStats::Clock::now();
    }
    ~TransferWait() {
        if (!stats_) return;
        ++stats_->waits;
        stats_->wait_time += TransferStats::Clock::now() - start_;
    }
private:
    TransferStats* stats_;
    TransferStats::Clock::time_point start_{};
};

inline void copy(void* destination, const void* source, std::size_t bytes, CopyKind kind, Stream stream) {
    if (bytes == 0U) return;
    const serve::StepFamilyCopyScope family(stream);  // STRIX_STEP_FAMILY_TIMER=2 only
    if (auto* stats = transfer_detail::current) {
        const auto start = TransferStats::Clock::now();
        const auto status = STRIX_DEVICE_RT(MemcpyAsync)(destination, source, bytes, kind, stream);
        const auto direction = kind == host_to_device ? TransferStats::upload :
            kind == device_to_host ? TransferStats::download :
            kind == device_to_device ? TransferStats::local : TransferStats::other;
        auto& copy = stats->copies[direction];
        ++copy.calls;
        copy.bytes += bytes;
        copy.host_time += TransferStats::Clock::now() - start;
        check(status, "device copy");
        return;
    }
    check(STRIX_DEVICE_RT(MemcpyAsync)(destination, source, bytes, kind, stream), "device copy");
}

inline void clear(void* destination, std::size_t bytes, Stream stream) {
    if (bytes == 0U) return;
    const serve::StepFamilyCopyScope family(stream);  // STRIX_STEP_FAMILY_TIMER=2 only
    check(STRIX_DEVICE_RT(MemsetAsync)(destination, 0, bytes, stream), "device clear");
}

class StreamOwner {
public:
    StreamOwner() { check(STRIX_DEVICE_RT(StreamCreateWithFlags)(&stream_, STRIX_DEVICE_RT(StreamNonBlocking)), "create stream"); }
    ~StreamOwner() { (void)STRIX_DEVICE_RT(StreamDestroy)(stream_); }
    StreamOwner(const StreamOwner&) = delete;
    StreamOwner& operator=(const StreamOwner&) = delete;
    [[nodiscard]] Stream get() const { return stream_; }
private:
    Stream stream_{};
};

// Borrowed upload sources (including stack arrays) must outlive queued
// reads even if a later launch fails before the normal validation fence.
// Construct this guard after the source and before its first transfer.
class StreamDrainOnError {
public:
    StreamDrainOnError(Stream stream, bool& poisoned) noexcept
        : stream_(stream), poisoned_(poisoned), exceptions_(std::uncaught_exceptions()) {}
    StreamDrainOnError(const StreamDrainOnError&) = delete;
    StreamDrainOnError& operator=(const StreamDrainOnError&) = delete;
    ~StreamDrainOnError() noexcept {
        if (std::uncaught_exceptions() > exceptions_ &&
            STRIX_DEVICE_RT(StreamSynchronize)(stream_) != STRIX_DEVICE_RT(Success)) poisoned_ = true;
    }

private:
    Stream stream_;
    bool& poisoned_;
    int exceptions_;
};

// A stream dependency is an ordered queue edge. Host waits are explicit and
// used only where an error must be observed before publishing host state.
class StreamEvent {
public:
    using Handle = STRIX_DEVICE_RT(Event_t);
    explicit StreamEvent(bool timed = false) {
        check(STRIX_DEVICE_RT(EventCreateWithFlags)(&event_, timed ? 0U : STRIX_DEVICE_RT(EventDisableTiming)),
              "create stream event");
    }
    ~StreamEvent() { (void)STRIX_DEVICE_RT(EventDestroy)(event_); }
    StreamEvent(const StreamEvent&) = delete;
    StreamEvent& operator=(const StreamEvent&) = delete;
    [[nodiscard]] Handle get() const noexcept { return event_; }
    void record(Stream producer) const {
        check(STRIX_DEVICE_RT(EventRecord)(event_, producer), "record stream event");
    }
    static void depend(Stream consumer, Handle ready) {
        check(STRIX_DEVICE_RT(StreamWaitEvent)(consumer, ready, 0), "enqueue stream dependency");
    }
    void wait() const {
        const TransferWait wait;
        check(STRIX_DEVICE_RT(EventSynchronize)(event_), "wait for stream event");
    }
private:
    Handle event_{};
};

inline void synchronize(Stream stream) {
    const TransferWait wait;
    check(STRIX_DEVICE_RT(StreamSynchronize)(stream), "synchronize stream");
}

// Record without submitting. A declined recording always exits capture mode and destroys
// its unfinished graph before the serial owner may enter the eager path.
template <class Work>
STRIX_DEVICE_RT(Graph_t) record_step_graph(Stream stream, bool& capturing, Work& work,
                                           const char** cause = nullptr, std::string* detail = nullptr) {
    const auto failed = [&](const char* why) {
        if (cause) *cause = why;
        return STRIX_DEVICE_RT(Graph_t){};
    };
    serve::step_family_prepare();  // STRIX_STEP_FAMILY_TIMER: device totals exist before the capture
    // The runtime's own reason for a refused capture reaches the receipt. A null stream is the legacy default
    // stream, which a runtime may refuse to capture on.
    const auto status_text = [&](Status status) {
        if (detail) *detail = ::strix::device::capture_detail_text(
            std::string(STRIX_DEVICE_RT(GetErrorString)(status)) + (stream ? "" : " (null stream)"));
    };
    if (const auto begin = STRIX_DEVICE_RT(StreamBeginCapture)(stream, STRIX_DEVICE_RT(StreamCaptureModeThreadLocal));
        begin != STRIX_DEVICE_RT(Success)) {
        status_text(begin);
        return failed("begin-capture");
    }

    capturing = true;
    bool enqueued = false;
    try {
        work();
        enqueued = true;
    } catch (...) {
        // Retry through the ordinary path once capture has ended. Its
        // checkpoint/rollback handles a failure that occurs there too.
        // The text names the call that was illegal during capture.
        if (detail) *detail = ::strix::device::capture_exception_text(std::current_exception());
    }
    STRIX_DEVICE_RT(Graph_t) graph{};
    const auto end = STRIX_DEVICE_RT(StreamEndCapture)(stream, &graph);
    capturing = false;
    if (enqueued && end == STRIX_DEVICE_RT(Success)) return graph;
    if (graph) (void)STRIX_DEVICE_RT(GraphDestroy)(graph);
    if (enqueued && end != STRIX_DEVICE_RT(Success)) status_text(end);
    if (end != STRIX_DEVICE_RT(Success) && end != STRIX_DEVICE_RT(ErrorStreamCaptureInvalidated)) {
        STRIX_DEVICE_RT(StreamCaptureStatus) state{};
        check(STRIX_DEVICE_RT(StreamIsCapturing)(stream, &state), "query failed step capture");
        if (state != STRIX_DEVICE_RT(StreamCaptureStatusNone)) check(end, "end step capture");
    }
    // A throwing body is usually an illegal call during capture (for example
    // a first-use allocation); the eager fallback then performs it.
    return failed(!enqueued ? "work-threw" : end == STRIX_DEVICE_RT(ErrorStreamCaptureInvalidated)
        ? "capture-invalidated" : "end-capture");
}

inline Status instantiate_step_graph(STRIX_DEVICE_RT(GraphExec_t)* executable, STRIX_DEVICE_RT(Graph_t) graph) {
#if defined(__HIPCC__)
    return hipGraphInstantiate(executable, graph, nullptr, nullptr, 0U);
#else
    return cudaGraphInstantiate(executable, graph, 0U);
#endif
}

enum class StepDescriptorUpload { ahead, captured, resident };

template <class Descriptor = session::StepDescriptor>
class BasicStepGraph {
public:
    BasicStepGraph() = default;
    ~BasicStepGraph() { release_input(); }
    BasicStepGraph(const BasicStepGraph&) = delete;
    BasicStepGraph& operator=(const BasicStepGraph&) = delete;

    [[nodiscard]] const Descriptor* capture_descriptor() const noexcept {
        return capturing_ && upload_ != StepDescriptorUpload::resident ? device_ : nullptr;
    }

    [[nodiscard]] bool capturing() const noexcept { return capturing_; }

    // An owner of an ahead-upload program may enqueue an update to its live
    // descriptor, then replay on the same stream without touching pinned input.
    [[nodiscard]] Descriptor* replay_descriptor() const noexcept {
        return exec_ && upload_ == StepDescriptorUpload::ahead ? device_ : nullptr;
    }

    void replay_device_descriptor(Stream stream, unsigned rows) {
        if (!replay_descriptor()) throw std::logic_error("step graph has no editable replay descriptor");
        check(STRIX_DEVICE_RT(GraphLaunch)(exec_, stream), "replay device step descriptor");
        submissions_.submitted(nodes_, rows);
        route_counter_.launched();
    }

    void invalidate() noexcept {
        discard_exec();
        policy_.invalidate();
    }

    void reset() noexcept {
        invalidate();
        policy_.reset();
    }

    // The owner fences work before releasing the executable and its descriptor.
    void release_input() noexcept {
        reset();
        if (device_) (void)STRIX_DEVICE_RT(Free)(std::exchange(device_, nullptr));
#if defined(__HIPCC__)
        if (staging_) (void)hipHostFree(std::exchange(staging_, nullptr));
#else
        if (staging_) (void)cudaFreeHost(std::exchange(staging_, nullptr));
#endif
    }

    // False means none of the captured work ran, so the caller can retry
    // eagerly. A launch error has uncertain submission status and propagates.
    // The serial owner drains the stream before returning or replacing storage.
    template <class Work>
    bool try_launch(Stream stream, bool enabled, unsigned rows, bool decode, bool stable_layout,
                    Descriptor input, Work&& work, bool capture_upload = false) {
        bind_upload(capture_upload ? StepDescriptorUpload::captured : StepDescriptorUpload::ahead);
        const auto action = policy_.select(enabled, rows, decode, stable_layout);
        if (action == session::StepReplayAction::eager) {
            invalidate();
            return false;
        }
        return submit(stream, rows, input, action, work);
    }

    // This owner binds a distinct physical shape to each instance. The same
    // staging and fallback contract applies to descriptors beyond one row.
    // The serial owner must wait for completion before it updates pinned staging
    // or the destination of a captured host reply.
    template <class Work>
    bool try_launch_bound(Stream stream, unsigned rows, Descriptor input, Work&& work,
                          StepDescriptorUpload upload = StepDescriptorUpload::ahead,
                          unsigned row_limit = session::step_replay_max_rows) {
        bind_upload(upload);
        const auto action = policy_.select_bound(rows, row_limit);
        if (action == session::StepReplayAction::eager) return false;
        if (action == session::StepReplayAction::capture) discard_exec();
        return submit(stream, rows, input, action, work);
    }

    // The producer and consumer share device-owned state. No host descriptor
    // allocation or copy is needed between replays. The owner supplies its
    // physical capacity, which is independent of the scalar descriptor limit.
    template <class Work>
    bool try_launch_resident(Stream stream, unsigned rows, Work&& work, unsigned row_limit) {
        return try_launch_bound(stream, rows, Descriptor{}, work, StepDescriptorUpload::resident, row_limit);
    }

    void count_node_kinds() noexcept { count_kinds_ = true; }
    [[nodiscard]] const GraphNodeCounts& node_kinds() const noexcept { return node_kinds_; }

    [[nodiscard]] unsigned instantiations() const noexcept { return instantiations_; }
    [[nodiscard]] const exec::StepGraphSubmissions& submissions() const noexcept { return submissions_; }
    // Why the last capture of this graph did not install ("none" after a success).
    [[nodiscard]] const char* capture_failure() const noexcept { return capture_failure_; }
    // The text of the exception a failed capture body threw (empty otherwise).
    [[nodiscard]] const std::string& capture_detail() const noexcept { return capture_detail_; }

#if defined(__CUDACC__) && !defined(__HIPCC__)
    // Program replay supplies a stable device block and stages its transfers
    // outside the graph. inspect runs on the candidate before it is installed.
    template <class Work, class Inspect>
    bool prepare_program(Stream capture_stream, unsigned rows, bool rebind, Work&& work, Inspect&& inspect) {
        const auto expected = rebind ? session::StepReplayAction::replay : session::StepReplayAction::capture;
        if (policy_.select_bound(rows) != expected || (exec_ != nullptr) != rebind)
            throw std::logic_error("CUDA graph update requires the captured step width");
        const exec::GraphRecording recording;
        const auto graph = record_step_graph(capture_stream, capturing_, work);
        if (!graph) return fail();
        static_assert(noexcept(inspect(graph)));
        const bool valid = inspect(graph);
        bool installed = false;
        if (valid && rebind && exec_) {
            cudaGraphExecUpdateResultInfo info{};
            installed = cudaGraphExecUpdate(exec_, graph, &info) == cudaSuccess &&
                        info.result == cudaGraphExecUpdateSuccess;
        } else if (valid && !rebind && !exec_) {
            installed = instantiate(graph, rows);
        }
        (void)cudaGraphDestroy(graph);
        if (installed) route_counter_.installed(recording);
        return installed || fail();
    }

    // A launch error can report prior asynchronous work. The caller treats it
    // as terminal instead of replaying work whose submission is uncertain.
    void launch_program(Stream stream) {
        check(cudaGraphLaunch(exec_, stream), "launch bound program graph");
        route_counter_.launched();
    }
#endif

private:
    void bind_upload(StepDescriptorUpload upload) noexcept {
        if (upload_ == upload) return;
        invalidate();
        upload_ = upload;
    }

    template <class Work>
    bool submit(Stream stream, unsigned rows, Descriptor input, session::StepReplayAction action, Work& work) {
        return exec::submit_graph(action == session::StepReplayAction::capture,
            [&] { return try_capture(stream, rows, work); }, [&] {
                if (upload_ == StepDescriptorUpload::resident) return true;
                *staging_ = input;
                return upload_ == StepDescriptorUpload::captured ||
                       STRIX_DEVICE_RT(MemcpyAsync)(device_, staging_, sizeof(input), host_to_device, stream) ==
                           STRIX_DEVICE_RT(Success);
            }, [&] {
                check(STRIX_DEVICE_RT(GraphLaunch)(exec_, stream), "launch step graph");
                submissions_.submitted(nodes_, rows);
                route_counter_.launched();
            },
            [&] { fail(); });
    }

    bool allocate_descriptor() noexcept {
        if (!device_) {
            void* address{};
            if (STRIX_DEVICE_RT(Malloc)(&address, sizeof(*device_)) != STRIX_DEVICE_RT(Success)) return false;
            device_ = static_cast<Descriptor*>(address);
        }
        if (!staging_) {
            void* address{};
#if defined(__HIPCC__)
            const auto status = hipHostMalloc(&address, sizeof(*staging_));
#else
            const auto status = cudaMallocHost(&address, sizeof(*staging_));
#endif
            if (status != STRIX_DEVICE_RT(Success)) return false;
            staging_ = static_cast<Descriptor*>(address);
        }
        return true;
    }

    bool instantiate(STRIX_DEVICE_RT(Graph_t) graph, unsigned rows = 1U) {
        const auto status = instantiate_step_graph(&exec_, graph);
        if (status != STRIX_DEVICE_RT(Success)) return false;
        policy_.captured(rows);
        ++instantiations_;
        return true;
    }

    template <class Work>
    bool try_capture(Stream stream, unsigned rows, Work& work) {
        if (upload_ != StepDescriptorUpload::resident && !allocate_descriptor()) return false;
        const auto capture = [&] {
            if (upload_ == StepDescriptorUpload::captured)
                copy(device_, staging_, sizeof(*device_), host_to_device, stream);
            work();
        };
        const exec::GraphRecording recording;
        capture_detail_.clear();
        const auto graph = record_step_graph(stream, capturing_, capture, &capture_failure_, &capture_detail_);
        if (!graph) return false;
        std::size_t count{};
        const bool inspected = inspect_raw_step_graph(graph, count, upload_ == StepDescriptorUpload::resident,
                                                       count_kinds_ ? &node_kinds_ : nullptr);
        const bool instantiated = inspected && instantiate(graph, rows);
        (void)STRIX_DEVICE_RT(GraphDestroy)(graph);
        if (instantiated) {
            nodes_ = count;
            route_counter_.installed(recording);
            capture_failure_ = "none";
        } else {
            capture_failure_ = inspected ? "instantiate" : "graph-inspection";
        }
        return instantiated;
    }

    bool fail() noexcept {
        discard_exec();
        policy_.fail();
        (void)STRIX_DEVICE_RT(GetLastError)();
        return false;
    }

    void discard_exec() noexcept {
        if (exec_) (void)STRIX_DEVICE_RT(GraphExecDestroy)(exec_);
        exec_ = nullptr;
        nodes_ = 0;
        node_kinds_ = {};
    }

    session::StepReplayPolicy policy_;
    StepDescriptorUpload upload_ = StepDescriptorUpload::ahead;
    Descriptor* device_{};
    Descriptor* staging_{};
    STRIX_DEVICE_RT(GraphExec_t) exec_{};
    bool capturing_{};
    unsigned instantiations_{};
    std::size_t nodes_{};
    const char* capture_failure_ = "none";
    std::string capture_detail_;
    GraphNodeCounts node_kinds_;
    bool count_kinds_{};
    exec::StepGraphSubmissions submissions_;
    exec::GraphRouteCounter route_counter_;
};

using StepGraph = BasicStepGraph<>;

template <class T>
class Buffer {
public:
    explicit Buffer(std::size_t elements) : size_(elements) {
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::invalid_argument("device buffer size overflow");
        if (elements == 0U) return;
        void* data{};
        check_device_allocation(STRIX_DEVICE_RT(Malloc)(&data, elements * sizeof(T)), "allocate device buffer");
        data_ = static_cast<T*>(data);
    }
    ~Buffer() {
        if (data_) (void)STRIX_DEVICE_RT(Free)(data_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    [[nodiscard]] T* data() const { return data_; }
    [[nodiscard]] std::span<T> span() const { return {data_, size_}; }
private:
    T* data_{};
    std::size_t size_{};
};

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Pinned host allocation with a device alias. Both views have one owner.
template <class T>
class MappedHostBuffer {
public:
    explicit MappedHostBuffer(std::size_t elements) : size_(elements) {
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::invalid_argument("mapped host buffer size overflow");
        if (elements == 0U) return;
        check_device_allocation(cudaHostAlloc(&host_, elements * sizeof(T), cudaHostAllocMapped), "allocate mapped host buffer");
        void* device = nullptr;
        const auto status = cudaHostGetDevicePointer(&device, host_, 0U);
        if (status != cudaSuccess) {
            (void)cudaFreeHost(host_);
            check(status, "map host buffer");
        }
        device_ = static_cast<T*>(device);
    }
    ~MappedHostBuffer() { if (host_) (void)cudaFreeHost(host_); }
    MappedHostBuffer(const MappedHostBuffer&) = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;
    [[nodiscard]] std::span<T> span() const noexcept { return {device_, size_}; }
private:
    void* host_{};
    T* device_{};
    std::size_t size_{};
};
#endif

}  // namespace strix::device::native

#undef STRIX_DEVICE_RT
#endif
