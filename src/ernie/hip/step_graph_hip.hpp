#pragma once
// ERNIE 5.5 rank step graphs: the HIP backend of StepGraphCache (step_graph_cache.hpp). Stream capture through the shared
// record_step_graph (thread-local capture mode; a refused capture always leaves capture mode and destroys its graph),
// the shared graph inspection and instantiation, hipGraphExecUpdate for the in-place argument update, hipGraphLaunch.
// One executable is in flight at a time: every update or destruction first waits for the last launch (an event recorded
// after it; the rank's steps synchronise at their head / seam download, so the wait is normally already satisfied).
#include "strix/device/runtime.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdio>
#include <string>

namespace strix::ernie::device::graph {

class HipStepGraphBackend {
public:
    using Graph = hipGraph_t;
    using Exec = hipGraphExec_t;

    HipStepGraphBackend() = default;
    HipStepGraphBackend(const HipStepGraphBackend&) = delete;
    HipStepGraphBackend& operator=(const HipStepGraphBackend&) = delete;
    ~HipStepGraphBackend() {
        if (done_) (void)hipEventDestroy(done_);
    }

    void bind(hipStream_t stream, unsigned rank) noexcept {
        stream_ = stream;
        rank_ = rank;
    }

    template <class Work>
    Graph capture(Work& work) {
        cause_ = "none";
        detail_.clear();
        Graph graph = ::strix::device::native::record_step_graph(stream_, capturing_, work, &cause_, &detail_);
        if (!graph) return refuse(nullptr);
        std::size_t count = 0U;
        if (!::strix::device::native::inspect_raw_step_graph(graph, count, false)) {
            cause_ = "graph-inspection";
            return refuse(graph);
        }
        nodes_ = count;
        return graph;
    }

    Exec instantiate(Graph graph) noexcept {
        Exec exec{};
        if (::strix::device::native::instantiate_step_graph(&exec, graph) == hipSuccess) return exec;
        (void)hipGetLastError();
        cause_ = "instantiate";
        report();
        return nullptr;
    }

    bool update(Exec exec, Graph graph) noexcept {
        retire();
        hipGraphNode_t error_node{};
        hipGraphExecUpdateResult result{};
        if (hipGraphExecUpdate(exec, graph, &error_node, &result) == hipSuccess && result == hipGraphExecUpdateSuccess)
            return true;
        (void)hipGetLastError();
        return false;
    }

    void launch(Exec exec) {
        ::strix::device::native::check(hipGraphLaunch(exec, stream_), "ERNIE step graph launch");
        if (!done_) ::strix::device::native::check(hipEventCreateWithFlags(&done_, hipEventDisableTiming), "ERNIE step graph event");
        ::strix::device::native::check(hipEventRecord(done_, stream_), "ERNIE step graph event");
    }

    void destroy(Graph graph) noexcept { (void)hipGraphDestroy(graph); }
    void destroy(Exec exec) noexcept {
        retire();
        (void)hipGraphExecDestroy(exec);
    }

    [[nodiscard]] std::size_t nodes() const noexcept { return nodes_; }

private:
    void retire() noexcept {
        if (done_) (void)hipEventSynchronize(done_);
    }
    Graph refuse(Graph graph) {
        if (graph) (void)hipGraphDestroy(graph);
        (void)hipGetLastError();
        report();
        return nullptr;
    }
    // The first refusal of this rank is printed with the runtime's reason; later ones are counted in the receipt.
    void report() noexcept {
        if (reported_) return;
        reported_ = true;
        std::fprintf(stderr, "strix-ernie-step-graphs/v1 rank=%u refused=1 cause=%s detail=%s\n", rank_, cause_,
                     detail_.empty() ? "-" : detail_.c_str());
    }

    hipStream_t stream_ = nullptr;
    hipEvent_t done_ = nullptr;
    unsigned rank_ = 0U;
    bool capturing_ = false;
    bool reported_ = false;
    const char* cause_ = "none";
    std::string detail_;
    std::size_t nodes_ = 0U;
};

}  // namespace strix::ernie::device::graph
