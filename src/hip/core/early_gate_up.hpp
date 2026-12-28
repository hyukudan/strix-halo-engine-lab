#pragma once
#include <hip/hip_runtime.h>
#include "strix/tier/early_gpu.hpp"

namespace strix::tier {
struct HipEarlyRuntime {
    using Stream = hipStream_t;
    using Event = hipEvent_t;
    static auto device(int* d) { return hipGetDevice(d); }
    static auto select(int d) { return hipSetDevice(d); }
    static auto create(Stream* s) { return hipStreamCreateWithFlags(s, hipStreamNonBlocking); }
    static auto create(Event* e) { return hipEventCreateWithFlags(e, hipEventDisableTiming); }
    static auto allocate(void** p, size_t n) { return hipMalloc(p, n); }
    static auto copy(void* d, const void* p, size_t n, Stream s) {
        return hipMemcpyAsync(d, p, n, hipMemcpyHostToDevice, s);
    }
    static auto read(void* d, const void* p, size_t n, Stream s) {
        return hipMemcpyAsync(d, p, n, hipMemcpyDeviceToHost, s);
    }
    static auto publish(void* d, const void* p, size_t n, Stream s) {
        return hipMemcpyAsync(d, p, n, hipMemcpyDeviceToDevice, s);
    }
    static auto record(Event e, Stream s) { return hipEventRecord(e, s); }
    static auto sync(Event e) { return hipEventSynchronize(e); }
    static auto sync(Stream s) { return hipStreamSynchronize(s); }
    static void release(void* p) { (void)hipFree(p); }
    static void destroy(Event e) { (void)hipEventDestroy(e); }
    static void destroy(Stream s) { (void)hipStreamDestroy(s); }
};
using HipEarlySlot = EarlyGpuSlot<HipEarlyRuntime>;
} // namespace strix::tier
