#pragma once
#include "strix/hip_launcher_catalog.hpp"
#include "strix/serial_session.hpp"
#include <memory>

namespace strix {
namespace dist::lockstep { struct Execution; }
// Trusted scheduler owner: retains model, scratch and session allocations and
// excludes conflicting writes/rebinding until this graph is drained/destroyed.
// The returned resource metadata is rechecked before and after every replay.
class HipSerialGraphResources {
public:
    virtual ~HipSerialGraphResources() = default;
    [[nodiscard]] virtual const ExecutionRuntimeResources& current() const = 0;
};

// Explicit experimental C1 complete-DAG capture/replay. No model qualification
// or admission is inferred from constructing this object. Resource budgets are
// supplied by the owner; internal HIP graph memory still needs native profiling.
//
// Device PLE mode (owner resources that also carry the host lookup): a host PLE prefetch in flight is a
// refusal at capture and at every replay, not a fallback; the owner does not start one while it replays.
// A capture that fails after the device PLE fork ends the capture, destroys its handles and leaves the
// catalog's device PLE owner either clean or quarantined (HipPleDeviceGather::usable), never half-forked.
// A graph keeps its catalog alive and destroys its executable before it lets go of it.
class HipSerialGraph {
public:
    HipSerialGraph(CompiledSerialExecution, std::shared_ptr<HipLauncherCatalog>,
        std::shared_ptr<const HipSerialGraphResources>, GraphMemoryRequest);
    ~HipSerialGraph();
    HipSerialGraph(const HipSerialGraph&) = delete;
    HipSerialGraph& operator=(const HipSerialGraph&) = delete;
    [[nodiscard]] EagerExecutionResult execute(SerialSessionContext&, std::uint32_t token);
    // The pair owns its capture cache and must release it before the serial
    // graph. This variant returns a checked winner and does not publish logits.
    [[nodiscard]] void* stream() const noexcept;
    [[nodiscard]] std::uint32_t execute_greedy(SerialSessionContext&, std::uint32_t token,
        dist::lockstep::Execution&, std::size_t messages);
    [[nodiscard]] bool drain() noexcept;
    [[nodiscard]] bool failed() const noexcept;
    [[nodiscard]] const GraphCapturePlan& capture_plan() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
namespace testing {
// Fixture only: the next device-PLE-overlap capture throws right after its fork, before any step (and so
// before the PLE step's join). Cleared when it fires; clear_serial_graph_capture_fault disarms it unfired.
void fail_next_serial_graph_capture_after_fork();
void clear_serial_graph_capture_fault();
}
} // namespace strix
