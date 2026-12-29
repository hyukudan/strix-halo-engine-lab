#pragma once

#include "strix/exec/shortcut_overlap_device.hpp"
#include <stdexcept>
#include <algorithm>

namespace strix::cuda::core {

struct ShortcutProbeReport {
    unsigned num_streams = 0;
    unsigned distinct_hw_queues = 0;
    bool concurrent = false;
    bool ok() const noexcept { return num_streams == 2; }
};

using Stamp = unsigned long long;
inline ShortcutProbeReport shortcut_intervals(Stamp a, Stamp b, Stamp c, Stamp d) {
    if (b <= a || d <= c) return {};
    const auto lo = std::max(a, c);
    const auto hi = std::min(b, d);
    const bool concurrent = hi > lo && static_cast<double>(hi - lo) >=
                                       0.15 * static_cast<double>(std::min(b - a, d - c));
    return {2, concurrent ? 2U : 1U, concurrent};
}

} // namespace strix::cuda::core

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace strix::cuda::core {

// Global nanosecond timestamps are comparable across SMs. Bound both
// elapsed time and iterations so even serialized queues can finish.
static __global__ void shortcut_stamp(Stamp* out) {
    Stamp start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (unsigned i = 0; i < 1000000; ++i) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start >= 2000000ULL) break;
    }
    out[0] = start;
    out[1] = now;
}

struct ShortcutBackend {
    using Stream = cudaStream_t;
    using Event = cudaEvent_t;
    using Report = ShortcutProbeReport;
    struct Options {};

    static bool create_stream(Stream& s, Options) {
        return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    }
    static bool allocate(void*& p, std::size_t bytes) { return cudaMalloc(&p, bytes) == cudaSuccess; }
    static bool create_event(Event& e) {
        return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    }
    static void record(Stream s, Event e) {
        const auto err = cudaEventRecord(e, s);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
    static void wait(Stream s, Event e) {
        const auto err = cudaStreamWaitEvent(s, e, 0);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
    static void drain(Stream s) { (void)cudaStreamSynchronize(s); }
    static void destroy_event(Event e) { (void)cudaEventDestroy(e); }
    static void destroy_stream(Stream s) { (void)cudaStreamDestroy(s); }
    static void release(void* p) { (void)cudaFree(p); }

    static Report hw_queue_probe(Stream main, Stream side, exec::ShortcutScratch scratch) {
        // Borrow the unused arena during initialization only.
        Stamp t[4]{};
        if (scratch.bytes < sizeof(t)) return {};
        auto* p = static_cast<Stamp*>(scratch.data);
        for (int pass = 0; pass < 2; ++pass) {
            shortcut_stamp<<<1, 1, 0, main>>>(p);
            if (cudaGetLastError() != cudaSuccess) return {};
            shortcut_stamp<<<1, 1, 0, side>>>(p + 2);
            if (cudaGetLastError() != cudaSuccess ||
                cudaStreamSynchronize(main) != cudaSuccess ||
                cudaStreamSynchronize(side) != cudaSuccess) return {};
        }
        if (cudaMemcpy(t, p, sizeof(t), cudaMemcpyDeviceToHost) != cudaSuccess) return {};
        return shortcut_intervals(t[0], t[1], t[2], t[3]);
    }
};

template<class SideArena>
using ShortcutOverlapCuda = exec::ShortcutOverlapDevice<ShortcutBackend, SideArena>;

} // namespace strix::cuda::core
#endif
