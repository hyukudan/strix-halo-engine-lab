// HIP executor of compiled stage programs: hipGraph capture/replay/rebind, multi-ticket staging slots,
// UMA direct-descriptor fast path, and STRIX_HIP_PROGRAM_GRAPH rollback flag (executor_hip.hpp).
#include "executor_hip.hpp"
#include "executor_hip_binding.hpp"

#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>

#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::exec {
namespace {

using session::StepReplayBlock;
using hip_detail::Staging;
using hip_detail::count_binding_kinds;
using hip_detail::node_kind;
using hip_detail::read_args;

void check(hipError_t e, const char* what) { hip_check_prefixed("hip spec executor: ", e, what); }

void launch_on_stream(const Program& program, std::size_t index, HipNodeKind kind, hipStream_t stream,
                      bool check_each_kernel) {
    const auto& launch = program.launches[index];
    switch (kind) {
    case HipNodeKind::kernel:
        launch.fn(std::span(program.args).subspan(launch.args_offset, launch.args_bytes), launch.grid, stream);
        if (check_each_kernel) check(hipGetLastError(), "enqueue bound launch");
        break;
    case HipNodeKind::copy_d2d: {
        const auto args = read_args<HipCopyArgs>(program, launch);
        check(hipMemcpyAsync(args.destination, args.source, args.bytes, hipMemcpyDeviceToDevice, stream), "copy");
        break;
    }
    case HipNodeKind::memset: {
        const auto args = read_args<HipMemsetArgs>(program, launch);
        check(hipMemsetAsync(args.destination, args.value, args.bytes, stream), "memset");
        break;
    }
    case HipNodeKind::copy_d2h_pinned: break;
    }
}

struct HipRuntimeOps {
    using GraphExec = hipGraphExec_t;
    using Event = hipEvent_t;

    hipStream_t stream = nullptr;
    hipStream_t capture_stream = nullptr;
    bool owns_stream = false;
    StepReplayBlock* descriptor_dev = nullptr;
    StepReplayBlock* descriptor_host = nullptr; // non-null only when UMA-mapped and owns_stream
    PrefillChunkDesc* prefill_chunk_dev = nullptr;
    PrefillChunkDesc* prefill_chunk_host = nullptr; // non-null only when UMA-mapped and owns_stream
    HipStepOut* output_dev = nullptr;

    explicit HipRuntimeOps(void* external) : stream(static_cast<hipStream_t>(external)) {
        try {
            if (!stream) {
                check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
                owns_stream = true;
            }
            check(hipStreamCreateWithFlags(&capture_stream, hipStreamNonBlocking), "create capture stream");

            int dev = 0;
            int integrated = 0;
            if (owns_stream) {
                if (hipGetDevice(&dev) == hipSuccess &&
                    hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
                    if (integrated != 0) {
                        StepReplayBlock* mapped_host = nullptr;
                        void* mapped_dev = nullptr;
                        if (hipHostMalloc(reinterpret_cast<void**>(&mapped_host), sizeof(StepReplayBlock),
                                          hipHostMallocMapped) == hipSuccess) {
                            if (hipHostGetDevicePointer(&mapped_dev, mapped_host, 0) == hipSuccess &&
                                mapped_dev != nullptr) {
                                descriptor_host = mapped_host;
                                descriptor_dev = static_cast<StepReplayBlock*>(mapped_dev);
                                std::construct_at(descriptor_host);
                            } else {
                                (void)hipHostFree(mapped_host);
                                (void)hipGetLastError();
                            }
                        } else {
                            (void)hipGetLastError();
                        }
                    }
                } else {
                    (void)hipGetLastError();
                }
            }
            if (!descriptor_dev) {
                check(hipMalloc(reinterpret_cast<void**>(&descriptor_dev), sizeof(StepReplayBlock)), "allocate descriptor");
            }
            if (owns_stream && integrated != 0) {
                PrefillChunkDesc* mapped_chunk_host = nullptr;
                void* mapped_chunk_dev = nullptr;
                if (hipHostMalloc(reinterpret_cast<void**>(&mapped_chunk_host), sizeof(PrefillChunkDesc),
                                  hipHostMallocMapped) == hipSuccess) {
                    if (hipHostGetDevicePointer(&mapped_chunk_dev, mapped_chunk_host, 0) == hipSuccess &&
                        mapped_chunk_dev != nullptr) {
                        prefill_chunk_host = mapped_chunk_host;
                        prefill_chunk_dev = static_cast<PrefillChunkDesc*>(mapped_chunk_dev);
                        std::construct_at(prefill_chunk_host);
                    } else {
                        (void)hipHostFree(mapped_chunk_host);
                        (void)hipGetLastError();
                    }
                } else {
                    (void)hipGetLastError();
                }
            }
            if (!prefill_chunk_dev) {
                check(hipMalloc(reinterpret_cast<void**>(&prefill_chunk_dev), sizeof(PrefillChunkDesc)),
                      "allocate prefill chunk descriptor");
            }
            check(hipMalloc(reinterpret_cast<void**>(&output_dev), sizeof(HipStepOut) * hip_detail::max_rows),
                  "allocate output");
        } catch (...) {
            release();
            throw;
        }
    }

    ~HipRuntimeOps() { release(); }

    void sync_streams() noexcept {
        if (stream) (void)hipStreamSynchronize(stream);
        if (capture_stream) (void)hipStreamSynchronize(capture_stream);
    }

    void release() noexcept {
        sync_streams();
        if (output_dev) {
            (void)hipFree(output_dev);
            output_dev = nullptr;
        }
        if (prefill_chunk_host) {
            (void)hipHostFree(prefill_chunk_host);
            prefill_chunk_host = nullptr;
            prefill_chunk_dev = nullptr;
        } else if (prefill_chunk_dev) {
            (void)hipFree(prefill_chunk_dev);
            prefill_chunk_dev = nullptr;
        }
        if (descriptor_host) {
            (void)hipHostFree(descriptor_host);
            descriptor_host = nullptr;
            descriptor_dev = nullptr;
        } else if (descriptor_dev) {
            (void)hipFree(descriptor_dev);
            descriptor_dev = nullptr;
        }
        if (capture_stream) {
            (void)hipStreamDestroy(capture_stream);
            capture_stream = nullptr;
        }
        if (owns_stream && stream) {
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
    }

    [[nodiscard]] StepReplayBlock* descriptor() const noexcept { return descriptor_dev; }
    [[nodiscard]] StepReplayBlock* uma_direct_descriptor() const noexcept { return descriptor_host; }
    [[nodiscard]] PrefillChunkDesc* prefill_chunk_descriptor() const noexcept { return prefill_chunk_dev; }
    [[nodiscard]] PrefillChunkDesc* uma_direct_prefill_chunk() const noexcept { return prefill_chunk_host; }
    [[nodiscard]] HipStepOut* output() const noexcept { return output_dev; }

    template <class Slot>
    void allocate_slot(Slot& slot) {
        check(hipHostMalloc(reinterpret_cast<void**>(&slot.staging), sizeof(Staging), hipHostMallocDefault),
              "allocate staging");
        std::construct_at(slot.staging);
        check(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming), "create ticket event");
    }

    template <class Slot>
    void destroy_slot(Slot& slot) noexcept {
        if (slot.done) {
            (void)hipEventDestroy(slot.done);
            slot.done = nullptr;
        }
        if (slot.staging) {
            (void)hipHostFree(slot.staging);
            slot.staging = nullptr;
        }
    }

    void destroy_graph(GraphExec& exec) noexcept {
        if (exec) {
            (void)hipGraphExecDestroy(exec);
            exec = nullptr;
        }
    }

    void copy_h2d(void* dst, const void* src, std::size_t bytes) {
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream), "upload descriptor");
    }

    void copy_d2h(void* dst, const void* src, std::size_t bytes) {
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream), "read back picks");
    }

    void launch_bound(const Program& program, std::size_t index, HipNodeKind kind) {
#if !defined(NDEBUG) || defined(STRIX_STRICT_GRAPH_CAPTURE)
        constexpr bool check_each = true;
#else
        constexpr bool check_each = false;
#endif
        launch_on_stream(program, index, kind, stream, check_each);
    }

    void check_launch_errors() { check(hipGetLastError(), "enqueue bound launch"); }

    bool capture_and_install(const Program& program, const HipProgramBinding& binding, bool rebind,
                             GraphExec& exec, HipGraphStats& stats) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(capture_stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        bool capture_ok = true;
        try {
            for (std::size_t i = 0; i < program.launches.size(); ++i) {
                launch_on_stream(program, i, node_kind(binding, i), capture_stream, /*check_each_kernel=*/true);
            }
        } catch (...) {
            capture_ok = false;
        }
        const hipError_t end_status = hipStreamEndCapture(capture_stream, &graph);
        if (!capture_ok || end_status != hipSuccess || !graph) {
            if (graph) (void)hipGraphDestroy(graph);
            (void)hipGetLastError();
            return false;
        }

        std::size_t node_count = 0;
        if (hipGraphGetNodes(graph, nullptr, &node_count) != hipSuccess || node_count == 0U) {
            (void)hipGraphDestroy(graph);
            (void)hipGetLastError();
            return false;
        }

        std::size_t kernels = 0, copies = 0, memsets = 0;
        count_binding_kinds(program, binding, kernels, copies, memsets);

        if (rebind && exec != nullptr) {
            hipGraphNode_t error_node = nullptr;
            hipGraphExecUpdateResult update_result = hipGraphExecUpdateError;
            const hipError_t upd = hipGraphExecUpdate(exec, graph, &error_node, &update_result);
            if (upd == hipSuccess && update_result == hipGraphExecUpdateSuccess) {
                (void)hipGraphDestroy(graph);
                ++stats.rebinds;
                stats.nodes = node_count;
                stats.kernels = kernels;
                stats.copies = copies;
                stats.memsets = memsets;
                return true;
            }
            (void)hipGetLastError();
            destroy_graph(exec);
        }

        hipGraphExec_t next_exec = nullptr;
        const hipError_t inst = hipGraphInstantiate(&next_exec, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (inst != hipSuccess || !next_exec) {
            (void)hipGetLastError();
            return false;
        }
        exec = next_exec;
        ++stats.instantiations;
        stats.nodes = node_count;
        stats.kernels = kernels;
        stats.copies = copies;
        stats.memsets = memsets;
        return true;
    }

    void launch_graph(GraphExec& exec) { check(hipGraphLaunch(exec, stream), "launch HIP program graph"); }

    void record_event(Event& event) { check(hipEventRecord(event, stream), "record ticket"); }

    void query_event(Event& event, bool& ready) {
        const auto status = hipEventQuery(event);
        if (status == hipErrorNotReady) {
            ready = false;
            return;
        }
        check(status, "poll ticket");
        ready = true;
    }

    void wait_event(Event& event) { check(hipEventSynchronize(event), "wait ticket"); }
};

} // namespace

struct HipExecutor::Impl {
    HipRuntimeOps ops;
    hip_detail::HipExecutorCore<HipRuntimeOps> core;

    Impl(void* external, bool enable_replay) : ops(external), core(ops, enable_replay) {}
};

HipExecutor::HipExecutor(void* stream, bool replay) : impl_(std::make_unique<Impl>(stream, replay)) {}
HipExecutor::~HipExecutor() = default;

session::StepReplayBlock* HipExecutor::descriptor() const noexcept { return impl_->ops.descriptor(); }
PrefillChunkDesc* HipExecutor::prefill_chunk_descriptor() const noexcept { return impl_->ops.prefill_chunk_descriptor(); }
HipStepOut* HipExecutor::output() const noexcept { return impl_->ops.output(); }
void* HipExecutor::stream() const noexcept { return impl_->ops.stream; }

HipTicket HipExecutor::submit(const Program& program, const HipStepIn& input, const HipProgramBinding& binding) {
    return impl_->core.submit(program, input, binding);
}

HipTicket HipExecutor::submit_prefill_chunk(const Program& program, const PrefillChunkDesc& chunk,
                                            const HipProgramBinding& binding, const PrefillChunkLimits& limits) {
    return impl_->core.submit_prefill_chunk(program, chunk, binding, limits);
}

bool HipExecutor::poll(HipTicket ticket, std::span<HipStepOut> out) { return impl_->core.poll(ticket, out); }

void HipExecutor::wait(HipTicket ticket, std::span<HipStepOut> out) { impl_->core.wait(ticket, out); }

void HipExecutor::invalidate(std::uint64_t layout_epoch) noexcept { impl_->core.invalidate(layout_epoch); }

HipGraphStats HipExecutor::graph_stats(const ProgramKey& key) const noexcept { return impl_->core.graph_stats(key); }

bool HipExecutor::graph_replay_enabled() const noexcept { return impl_->core.graph_replay_enabled(); }

std::size_t HipExecutor::in_flight_tickets() const noexcept { return impl_->core.in_flight_tickets(); }

std::vector<std::uint32_t> hip_greedy_decode(HipExecutor& executor, const Program& step, std::uint32_t token,
                                             std::uint32_t position, std::uint32_t steps,
                                             const HipProgramBinding& binding, const HipStepHook& on_step,
                                             const HipStepPicker& pick) {
    if (step.key.rows != 1) throw std::invalid_argument("HIP greedy decode runs one row");
    std::vector<std::uint32_t> picks;
    picks.reserve(steps);
    for (std::uint32_t i = 0; i < steps; ++i) {
        session::StepReplayRow row{};
        row.input = {position + i, token};
        row.flags = session::step_replay_valid;
        const HipStepIn input{std::span(&row, 1), 0U, i, 0U};
        if (on_step) on_step(token, position + i);
        const Program& program = pick ? pick(position + i) : step;
        if (program.key.rows != 1) throw std::invalid_argument("HIP greedy decode runs one row");
        HipStepOut out{};
        executor.wait(executor.submit(program, input, binding), std::span(&out, 1));
        if (out.status != 0U) break;
        picks.push_back(out.id);
        token = out.id;
    }
    return picks;
}

} // namespace strix::exec
