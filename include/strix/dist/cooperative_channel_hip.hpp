#pragma once

#include <hip/hip_runtime.h>
#include "strix/dist/open_transport.hpp"
#include "strix/dist/link_cost.hpp"
#include "strix/dist/staged_ready_hip.hpp"

#include <functional>
#include <memory>

namespace strix::device { struct Topology; }

namespace strix::dist::coop {

// The caller retains the opened link through the engine hello and channel teardown.
[[nodiscard]] OpenedTransport open_cooperative_channel(const device::Topology* topology, unsigned rank,
                                                      const std::string& transport, bool allow_local = true,
                                                      bool replay_coherent = false);

// Startup only. Fits dispatch plus return against total wire bytes.
[[nodiscard]] LinkCost measure_roundtrip(OpenedTransport& link, unsigned rank, hipStream_t stream);

struct Frame {
    std::uint64_t ticket;
    unsigned tag, rows, bytes, reply_bytes, slots, mode;
};
static_assert(sizeof(Frame) == 32);

struct Transaction {
    ProducerStage tx;
    Frame* header;
    ConsumerStage rx;
    const void* host_reply; // readable only after the acquire has completed
};

#if defined(__HIPCC__)
// Single-CTA producers initialize their own epoch. The CPU can therefore
// submit more than a ring's worth of layers without rearming a live flag.
__device__ inline void publish_frame(ProducerStage stage) {
    if (threadIdx.x == 0)
        __hip_atomic_store(&stage.flag->ready, stage.token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    publish_staged_block_lean(stage.flag, stage.counter, stage.token, 1U);
}
#endif

class HipAsyncChannel {
public:
    using Responder = std::function<void(Frame, const void*, ProducerStage, hipStream_t)>;
    HipAsyncChannel(OpenedTransport& link, unsigned rank, unsigned capacity, unsigned idle_spin_us = 2000);
    ~HipAsyncChannel();
    // Owner only. One ordered stream: produce -> independent work -> acquire
    // -> consume, before the next producer may reuse this slot. On link loss
    // replay can finish outstanding jobs on a separate local workspace.
    void start(Responder replay = {});
    [[nodiscard]] Transaction reserve();
    void acquire(const Transaction& job, hipStream_t stream);
    [[nodiscard]] bool connected() const;
    void check() const;
    void stop();
    // Helper only. The callback must publish the reply after its last RX read.
    void serve(hipStream_t stream, const Responder& respond);
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace strix::dist::coop
