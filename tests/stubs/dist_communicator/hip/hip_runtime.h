#pragma once
// Synchronous CPU stand-in for the HIP runtime calls of src/dist_communicator.cpp (host contract tests only): device
// memory is host memory, every copy completes at once, events are complete when recorded. No device or DMA evidence.
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>

enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorNotReady = 600 };
struct StubStream {};
struct StubEvent { bool recorded = false; unsigned flags = 0; };
using hipStream_t = StubStream*;
using hipEvent_t = StubEvent*;
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault };
enum hipDeviceAttribute_t { hipDeviceAttributeHostNativeAtomicSupported = 1, hipDeviceAttributeIntegrated = 2,
                            hipDeviceAttributeClockRate = 3, hipDeviceAttributeMultiprocessorCount = 4 };
using hipDeviceptr_t = void*;
inline constexpr unsigned hipMemRangeHandleTypeDmaBufFd = 1U;
hipError_t hipMemGetHandleForAddressRange(int*, hipDeviceptr_t, std::size_t, unsigned, unsigned);
inline constexpr unsigned hipHostMallocDefault = 0U, hipHostMallocPortable = 1U, hipHostMallocMapped = 2U,
                          hipHostMallocCoherent = 4U, hipHostMallocNonCoherent = 8U;
inline constexpr unsigned hipHostRegisterDefault = 0U, hipHostRegisterMapped = 2U, hipExtHostRegisterCoarseGrained = 8U;
inline constexpr unsigned hipEventDefault = 0U, hipEventDisableTiming = 2U, hipEventReleaseToSystem = 4U;
inline constexpr unsigned hipEventReleaseToDevice = 8U, hipEventDisableSystemFence = 16U;
inline constexpr unsigned hipMallocSignalMemory = 16U, hipStreamWaitValueGte = 0U;
inline constexpr unsigned hipDeviceMallocUncached = 32U;
inline constexpr unsigned hipStreamDefault = 0U, hipStreamNonBlocking = 1U;

inline const char* hipGetErrorString(hipError_t) { return "hip stub error"; }
inline const char* hipGetErrorName(hipError_t) { return "hip stub error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
// Failure-path seams of the host tests: the allocations of this stub that are live, and one injected failure
// (n > 0: the n-th allocation from now reports out of memory, once).
inline std::atomic<long> stub_live_allocations{0};
inline std::atomic<long> stub_fail_allocation_in{0};
inline bool stub_allocation_fails() {
    return stub_fail_allocation_in.load() > 0 && stub_fail_allocation_in.fetch_sub(1) == 1;
}
inline hipError_t hipMalloc(void** p, std::size_t n) {
    *p = stub_allocation_fails() ? nullptr : std::calloc(1U, n == 0U ? 1U : n);
    if (*p) ++stub_live_allocations;
    return *p ? hipSuccess : hipErrorOutOfMemory;
}
// Real HIP pinned host allocations are sufficiently aligned for StagedReady (alignas(64)).
// malloc/calloc only promises max_align_t and made the CPU stub itself undefined for placement-new StagedReady.
inline hipError_t hipHostMalloc(void** p, std::size_t n, unsigned = 0U) {
    constexpr std::size_t alignment = 64U;
    if (n > (~std::size_t{0}) - (alignment - 1U)) return hipErrorOutOfMemory;
    const std::size_t bytes = ((n == 0U ? 1U : n) + alignment - 1U) & ~(alignment - 1U);
    *p = stub_allocation_fails() ? nullptr : std::aligned_alloc(alignment, bytes);
    if (!*p) return hipErrorOutOfMemory;
    std::memset(*p, 0, bytes);
    ++stub_live_allocations;
    return hipSuccess;
}
inline hipError_t stub_free(void* p) {
    if (p) --stub_live_allocations;
    std::free(p);
    return hipSuccess;
}
inline hipError_t hipFree(void* p) { return stub_free(p); }
inline void* stub_signal = nullptr;
inline hipError_t hipExtMallocWithFlags(void** p, std::size_t n, unsigned flags) {
    const auto status = hipMalloc(p, n);
    if (flags == hipMallocSignalMemory) stub_signal = *p;
    return status;
}
inline hipError_t hipStreamWaitValue64(hipStream_t, void*, unsigned long long, unsigned, unsigned long long) {
    return hipSuccess;
}
inline hipError_t hipHostFree(void* p) { return stub_free(p); }
inline hipError_t hipHostRegister(void*, std::size_t, unsigned) { return hipSuccess; }
inline hipError_t hipHostUnregister(void*) { return hipSuccess; }
inline hipError_t hipHostGetDevicePointer(void** p, void* host, unsigned) { *p = host; return hipSuccess; }
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attribute, int) {
    *value = attribute == hipDeviceAttributeHostNativeAtomicSupported ? 1
           : attribute == hipDeviceAttributeClockRate ? 1000000
           : attribute == hipDeviceAttributeMultiprocessorCount ? 40 : 0;
    return hipSuccess;
}
inline hipError_t hipMemset(void* p, int v, std::size_t n) { std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, std::size_t n, hipStream_t) { return hipMemset(p, v, n); }
inline hipError_t hipMemcpy(void* d, const void* s, std::size_t n, hipMemcpyKind) { std::memcpy(d, s, n); return hipSuccess; }
inline thread_local unsigned stub_d2h_copies = 0;
inline hipError_t hipMemcpyAsync(void* d, const void* s, std::size_t n, hipMemcpyKind kind, hipStream_t) {
    if (kind == hipMemcpyDeviceToHost) ++stub_d2h_copies;
    std::memcpy(d, s, n);
    return hipSuccess;
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = new StubStream; return hipSuccess; }
inline hipError_t hipStreamCreate(hipStream_t* s) { return hipStreamCreateWithFlags(s, 0U); }
inline hipError_t hipStreamDestroy(hipStream_t s) { delete s; return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t (*stub_create)(hipEvent_t*, unsigned) = nullptr;
inline hipError_t (*stub_query)(hipEvent_t) = nullptr;
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned flags) {
    if (stub_create) return stub_create(e, flags);
    *e = new StubEvent{false, flags};
    return hipSuccess;
}
inline hipError_t hipEventCreate(hipEvent_t* e) { return hipEventCreateWithFlags(e, 0U); }
inline thread_local unsigned stub_event_records = 0;
inline thread_local unsigned stub_system_releases = 0;
inline hipError_t hipEventRecord(hipEvent_t e, hipStream_t = nullptr) {
    ++stub_event_records;
    if (e->flags & hipEventReleaseToSystem) ++stub_system_releases;
    e->recorded = true;
    return hipSuccess;
}
inline hipError_t hipEventQuery(hipEvent_t event) { return stub_query ? stub_query(event) : hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t e) { delete e; return hipSuccess; }
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) { *ms = 0.0F; return hipSuccess; }
