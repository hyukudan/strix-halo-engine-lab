#pragma once
// System-scope producer publication and consumer lifetime gates.
#include "channel.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/pair/producer_publish_hip.hpp"
#include "channel_wait.hpp"
#include "strix/dist/replay_ring.hpp"
namespace strix::xport {

// The first node of a channel or DMA round advances the same four-word ring.
__device__ __forceinline__ void acquire_replay_base(std::uint64_t* device_base, std::uint64_t* device_epoch,
                                                    const std::uint64_t* mapped_ring) {
    const std::uint64_t epoch = *device_epoch;
    *device_epoch = epoch + 1U;
    *device_base = __hip_atomic_load(mapped_ring + (epoch % dist::kReplayRingEpochs) * dist::kReplayRingStride,
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void publish(const ProducerTarget& t, unsigned blocks) {
    pair::producer_publish(t, blocks);
}

// Shader cycles a bounded wait has spent (RxView::budget unit): clock64() deltas summed once per poll, each taken modulo
// 2^20. RDNA's clock64() is the 20-bit SHADER_CYCLES register (a plain s_getreg); one poll is far below 2^20 cycles, so
// a wider counter loses nothing and a longer gap (the wave descheduled) only makes the backstop later. No message is
// sent inside the poll loop: the former meter read the wall clock there (wall_clock64 = s_sendmsg_rtn REALTIME on RDNA 3)
// and that bounded form hung the GLM TP2 MTP verify consumer on gfx1151 even with a budget it could not reach.
inline constexpr std::uint32_t kWaitCycleMask = (1U << 20) - 1U;
struct WaitMeter {
    std::uint64_t spent = 0;
    std::uint32_t last = 0;
    bool bounded = false;
    __device__ __forceinline__ explicit WaitMeter(const RxView& v) : bounded(v.budget != 0 && v.abort != nullptr) {
        if (bounded) last = static_cast<std::uint32_t>(clock64());
    }
    // True once a bounded view's budget has run out; an unbounded view never expires (and never reads the clock).
    __device__ __forceinline__ bool expired(const RxView& v) {
        if (!bounded) return false;
        const auto now = static_cast<std::uint32_t>(clock64());
        spent += (now - last) & kWaitCycleMask;
        last = now;
        return spent > v.budget;
    }
};
struct DeviceRxPoll {
    const RxView& view;
    WaitMeter meter{view};

    __device__ __forceinline__ std::uint64_t load_rx() const {
        return __hip_atomic_load(view.flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ __forceinline__ std::uint64_t load_gate() const {
        return __hip_atomic_load(view.gate, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __device__ __forceinline__ bool aborted() const {
        return view.abort && __hip_atomic_load(view.abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
    }
    __device__ __forceinline__ void release_gate(std::uint64_t seen) const {
        __hip_atomic_store(view.gate, seen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __device__ __forceinline__ bool expired() { return meter.expired(view); }
    __device__ __forceinline__ void record_abort(std::uint64_t sequence) const {
        // Keep the first device expiry for the host progress thread.
        std::uint64_t expected = 0;
        (void)__hip_atomic_compare_exchange_strong(view.abort, &expected, sequence, __ATOMIC_RELAXED,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ __forceinline__ void pause_rx() const { __builtin_amdgcn_s_sleep(2); }
    __device__ __forceinline__ void pause_gate() const { __builtin_amdgcn_s_sleep(1); }
};

// All threads of the first consumer kernel call this before reading the payload.
// One lane per block acquires the RX release via the gate or the system-scope
// flag, then shares the result at the block barrier. Terminal RX or an expired
// wait traps before the block can read its payload.
__device__ __forceinline__ void wait_view(const RxView& v) {
    __shared__ bool block_failed;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const bool first_block = blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0;
        DeviceRxPoll poll{v};
        block_failed = !wait_rx_lane(pair::device_sequence(v.sequence, v.sequence_base), v.gate != nullptr, first_block, poll);
    }
    __syncthreads();
    if (block_failed) __builtin_trap();
}

}  // namespace strix::xport
#endif
