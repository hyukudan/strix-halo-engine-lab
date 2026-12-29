#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>

#if defined(__CUDACC__)
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#define STRIX_VISIT_BARRIER_HD __host__ __device__
#else
#define STRIX_VISIT_BARRIER_HD
#endif

namespace strix::cuda::core::visit_barrier {

// Grid barrier of a persistent visit kernel (exec::plan_persistent_visits: one kernel per layer visit, its cut groups
// as phases). Phase p + 1 of any block starts only after every block of the grid finished phase p and its stores are
// visible, which is the ordering a launch boundary gives the split chain; each phase runs the same inline bodies, so
// the stored bits are unchanged. One zeroed word per barrier.
//
// Precondition (cooperative launch within occupancy limits): every block of the grid is resident
// at once. A block that could only start after another one ends would never arrive and the kernel would not finish.
// Every block crosses every barrier (no early return), and the words are zeroed before each launch, a graph replay
// included: the counts record arrivals, while grid.sync supplies the phase boundary.
struct Words {
    unsigned* arrived;  // [barrier], zero before the launch
    unsigned blocks;    // blocks of the grid
};

[[nodiscard]] constexpr std::size_t word_count(unsigned barriers) noexcept { return barriers; }

// Capacity alone does not guarantee progress on an ordinary launch.
[[nodiscard]] constexpr bool resident(unsigned blocks, unsigned processors, unsigned blocks_per_processor) noexcept {
    return blocks != 0U && processors != 0U && blocks_per_processor != 0U &&
           blocks <= static_cast<unsigned long long>(processors) * blocks_per_processor;
}

// Keep the allocation pinned to one ordered stream until its backend releases it.
struct Owner {
    std::mutex mutex;
    const void* words{};
    int device{};
    const void* stream{};
};
inline Owner& owner() noexcept {
    static Owner state;
    return state;
}
[[nodiscard]] inline bool claim(const void* words, int device, const void* stream) noexcept {
    if (!words || device < 0) return false;
    auto& state = owner();
    const std::lock_guard lock(state.mutex);
    if (state.words) return state.words == words && state.device == device && state.stream == stream;
    state.words = words;
    state.device = device;
    state.stream = stream;
    return true;
}
inline void release(const void* words) noexcept {
    auto& state = owner();
    const std::lock_guard lock(state.mutex);
    if (state.words == words) state.words = nullptr;
}

#if defined(__CUDACC__)
// An ordinary grid can strand a waiting CTA even if occupancy predicts a fit.
// Decline before enqueue so callers can issue the split chain on this stream.
template<class... KArgs, class... Args>
inline cudaError_t launch_cooperative(const void* words, void (*kernel)(KArgs...), dim3 grid, dim3 block,
                                      cudaStream_t stream, Args... args) {
    int device = 0, cooperative = 0, processors = 0, per_processor = 0;
    if (grid.y != 1U || grid.z != 1U || !stream || stream == cudaStreamPerThread) return cudaErrorNotSupported;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device) != cudaSuccess ||
        !cooperative ||
        cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_processor, kernel,
                                                       static_cast<int>(block.x * block.y * block.z), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return cudaErrorNotSupported;
    }
    if (processors <= 0 || per_processor <= 0 ||
        !resident(grid.x, static_cast<unsigned>(processors), static_cast<unsigned>(per_processor)) ||
        !claim(words, device, stream)) return cudaErrorNotSupported;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const auto status = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
    if (status == cudaErrorCooperativeLaunchTooLarge || status == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        return cudaErrorNotSupported;
    }
    return status;
}

template<class T>
using DeviceAtomic = ::cuda::atomic_ref<T, ::cuda::thread_scope_device>;

// Called by every thread of every block, with the same barrier index in the same order.
__device__ __forceinline__ void cross(const Words& words, unsigned index) {
    __syncthreads();
    if (threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U) {
        DeviceAtomic<unsigned> arrived(words.arrived[index]);
        arrived.fetch_add(1U, ::cuda::memory_order_acq_rel);
    }
    cooperative_groups::this_grid().sync();
}
#endif

// Self-clearing, epoch-tagged barriers of a kernel a graph may replay. Each barrier owns two 64-bit device words,
// `arrived` and `passed`, each holding (epoch << 32 | count). A block counts itself with a compare-and-swap that
// restarts the count at one whenever the word's tag is not the launch's epoch, so whatever an earlier launch left
// there (a partial count of a launch that did not finish, any old value) is never counted: no launch can pass a
// barrier on another launch's arrivals. `passed` counts the blocks that left the barrier and the last one zeroes both
// words, so a graph replay (same epoch: the argument is frozen at capture) finds them clean without a clearing node:
// a block leaves only after every block arrived and counts itself only after it left, so when the count is complete
// no block still reads `arrived`.
//
// Epochs: next_epoch() per launch call (never 0, the tag of cleared words). An eager launch therefore never shares
// its epoch with any earlier launch. A captured launch keeps the epoch of its capture for every replay; a replay that
// stopped inside a barrier could leave a partial count under that same epoch, which only happens when the kernel
// itself faulted (a launch that fails to start touches no word), and a faulted kernel leaves the context unusable.
// The host still zeroes the words before the next launch after any failed stage it sees (belt and braces).
// Same cooperative launch and stream ownership requirements as above.
inline constexpr unsigned kClearingWordsPerBarrier = 2U;  // 64-bit words
[[nodiscard]] constexpr std::size_t clearing_bytes(unsigned barriers) noexcept {
    return std::size_t{barriers} * kClearingWordsPerBarrier * sizeof(unsigned long long);
}
[[nodiscard]] inline unsigned next_epoch() noexcept {
    static std::atomic<unsigned> epoch{0U};
    unsigned value = epoch.fetch_add(1U, std::memory_order_relaxed) + 1U;
    while (value == 0U) value = epoch.fetch_add(1U, std::memory_order_relaxed) + 1U;
    return value;
}
// The tagged count a word holds after `count` blocks of launch `epoch` counted themselves on it.
[[nodiscard]] STRIX_VISIT_BARRIER_HD constexpr unsigned long long tagged(unsigned epoch, unsigned count) noexcept {
    return (static_cast<unsigned long long>(epoch) << 32U) | count;
}
// One counting step (the device's compare-and-swap computes exactly this from the word it read): continue this
// epoch's count, or restart it at one over anything else.
[[nodiscard]] STRIX_VISIT_BARRIER_HD constexpr unsigned long long counted(unsigned long long word, unsigned epoch) noexcept {
    return static_cast<unsigned>(word >> 32U) == epoch ? word + 1U : tagged(epoch, 1U);
}

struct ClearingWords {
    unsigned long long* words;  // [barrier][arrived, passed], 8-byte aligned, zero before the first launch
    unsigned blocks;
    unsigned epoch;  // next_epoch() of this launch call; never 0
};

#if defined(__CUDACC__)
namespace detail {
__device__ __forceinline__ unsigned long long count_in(unsigned long long* word, unsigned epoch) {
    DeviceAtomic<unsigned long long> counter(*word);
    auto seen = counter.load(::cuda::memory_order_acquire);
    for (;;) {
        const unsigned long long next = counted(seen, epoch);
        if (counter.compare_exchange_weak(seen, next, ::cuda::memory_order_acq_rel,
                                          ::cuda::memory_order_acquire)) return next;
    }
}
}  // namespace detail

// Called by every thread of every block, with the same barrier index in the same order.
__device__ __forceinline__ void cross(const ClearingWords& words, unsigned index = 0U) {
    __syncthreads();
    const bool leader = threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U;
    auto* const arrived = words.words + std::size_t{index} * kClearingWordsPerBarrier;
    if (leader) (void)detail::count_in(arrived, words.epoch);
    cooperative_groups::this_grid().sync();
    if (leader && detail::count_in(arrived + 1, words.epoch) == tagged(words.epoch, words.blocks)) {
        DeviceAtomic<unsigned long long>(arrived[1]).store(0ULL, ::cuda::memory_order_release);
        DeviceAtomic<unsigned long long>(arrived[0]).store(0ULL, ::cuda::memory_order_release);
    }
    __syncthreads();
}
#endif

}  // namespace strix::cuda::core::visit_barrier
