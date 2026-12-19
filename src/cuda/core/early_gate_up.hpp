#pragma once
#include <cuda_runtime.h>
#include "strix/tier/early_gpu.hpp"

namespace strix::cuda::core {
struct Mxfp4Routes;
cudaError_t enqueue_mxfp4_squared_stage(Mxfp4Routes, cudaStream_t, bool);
}

namespace strix::tier {
struct CudaEarlyRuntime {
    using Stream = cudaStream_t;
    using Event = cudaEvent_t;
    static auto device(int* d) { return cudaGetDevice(d); }
    static auto select(int d) { return cudaSetDevice(d); }
    static auto create(Stream* s) { return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking); }
    static auto create(Event* e) { return cudaEventCreateWithFlags(e, cudaEventDisableTiming); }
    static auto allocate(void** p, size_t n) { return cudaMalloc(p, n); }
    static auto copy(void* d, const void* p, size_t n, Stream s) {
        return cudaMemcpyAsync(d, p, n, cudaMemcpyHostToDevice, s);
    }
    static auto read(void* d, const void* p, size_t n, Stream s) {
        return cudaMemcpyAsync(d, p, n, cudaMemcpyDeviceToHost, s);
    }
    static auto publish(void* d, const void* p, size_t n, Stream s) {
        return cudaMemcpyAsync(d, p, n, cudaMemcpyDeviceToDevice, s);
    }
    static auto record(Event e, Stream s) { return cudaEventRecord(e, s); }
    static auto sync(Event e) { return cudaEventSynchronize(e); }
    static auto sync(Stream s) { return cudaStreamSynchronize(s); }
    static void release(void* p) { (void)cudaFree(p); }
    static void destroy(Event e) { (void)cudaEventDestroy(e); }
    static void destroy(Stream s) { (void)cudaStreamDestroy(s); }
};
using CudaEarlySlot = EarlyGpuSlot<CudaEarlyRuntime>;
} // namespace strix::tier
