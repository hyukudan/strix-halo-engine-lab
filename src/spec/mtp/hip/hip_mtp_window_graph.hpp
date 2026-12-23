#pragma once

#include "strix/device/runtime.hpp"
#include "strix/hip_check.hpp"
#include "strix/spec/mtp/mtp_window_schedule.hpp"

#include <atomic>
#include <optional>

namespace strix {

// One executable per owner. The first instance is retained for another use
// of exactly the same key. A host-scalar program at an advanced frontier
// executes eagerly instead of paying to instantiate a new graph at every
// generated token (spec::mtp_window_graph_action).
class HipMtpWindowGraph {
public:
    HipMtpWindowGraph() = default;
    ~HipMtpWindowGraph() { if (exec_) (void)hipGraphExecDestroy(exec_); }
    HipMtpWindowGraph(const HipMtpWindowGraph&) = delete;
    HipMtpWindowGraph& operator=(const HipMtpWindowGraph&) = delete;

    [[nodiscard]] spec::MtpWindowGraphAction action(const spec::MtpWindowGraphKey& key,
        const spec::MtpWindowFrontier& frontier) const noexcept {
        return spec::mtp_window_graph_action(!declined_, installed_ ? &*installed_ : nullptr, key, frontier);
    }

    template<class Work>
    bool record(const spec::MtpWindowGraphKey& key, const spec::MtpWindowFrontier& frontier,
        hipStream_t stream, Work&& work) {
        bool capturing = false;
        const auto graph = device::native::record_step_graph(stream, capturing, work);
        if (!graph) {
            declined_ = true;
            return false;
        }
        const auto status = device::native::instantiate_step_graph(&exec_, graph);
        (void)hipGraphDestroy(graph);
        if (status != hipSuccess) {
            if (exec_) (void)hipGraphExecDestroy(exec_);
            exec_ = nullptr;
            declined_ = true;
            return false;
        }
        installed_ = spec::MtpWindowGraphInstall{key, frontier};
        return true;
    }

    void launch(hipStream_t stream) const {
        std::atomic_thread_fence(std::memory_order_release);
        hip_check(hipGraphLaunch(exec_, stream), "launch fixed MTP graph");
    }

private:
    std::optional<spec::MtpWindowGraphInstall> installed_;
    hipGraphExec_t exec_ = nullptr;
    bool declined_ = false;
};

} // namespace strix
