#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "launch_context_table.hpp"  // Context, context_value

namespace strix::cuda_core::launch_smem {

inline Context current_context() {
#if CUDART_VERSION >= 12050
    // Resolve through cudart to keep the runtime-only link contract.
    static const auto get_id = []() -> decltype(&cuCtxGetId) {
        void* entry = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuCtxGetId", &entry, 12000U, cudaEnableDefault) != cudaSuccess)
            return nullptr;
        return reinterpret_cast<decltype(&cuCtxGetId)>(entry);
    }();
    unsigned long long id = 0;
    if (get_id && get_id(nullptr, &id) == CUDA_SUCCESS) return id;
#endif
    return std::nullopt;
}

inline cudaError_t set_ceiling(const void* kernel, int bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

// Configure max dynamic shared memory once per (CUDA context, kernel) to the device opt-in ceiling (C21).
inline cudaError_t ensure_smem(const void* kernel, std::size_t bytes) {
    if (bytes <= 48U * 1024U) return cudaSuccess;
    int ceiling = 0;
    const cudaError_t st = context_value(
        current_context(), kernel,
        [kernel, bytes](int& out) -> cudaError_t {
            int device = 0, optin = 0;
            if (const auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
            if (const auto e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
                e != cudaSuccess)
                return e;
            cudaFuncAttributes attr{};
            if (const auto e = cudaFuncGetAttributes(&attr, kernel); e != cudaSuccess) return e;
            if (optin <= 0 || attr.sharedSizeBytes >= static_cast<std::size_t>(optin)) return cudaErrorInvalidValue;
            const int limit = optin - static_cast<int>(attr.sharedSizeBytes);
            if (static_cast<std::size_t>(limit) < bytes) return cudaErrorInvalidValue;
            out = limit;
            return set_ceiling(kernel, limit);
        },
        ceiling);
    if (st != cudaSuccess) return st;
    return bytes <= static_cast<std::size_t>(ceiling) ? cudaSuccess : cudaErrorInvalidValue;
}

// Configure preferred shared memory carveout once per (CUDA context, kernel).
inline cudaError_t ensure_max_carveout(const void* kernel) {
    // Distinct key namespace from ensure_smem (offset by 1 byte on the pointer value is safe as opaque table key).
    const void* key = reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(kernel) ^ 1U);
    int done = 0;
    return context_value(
        current_context(), key,
        [kernel](int& out) -> cudaError_t {
            const auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
            if (e == cudaSuccess) out = 1;
            return e;
        },
        done);
}

// Per-context SM count (C01: safe across multi-GPU / context switches).
inline cudaError_t current_sm_count(int& out_sms) {
    static constexpr int kSmCountKey = 0;
    return context_value(
        current_context(), &kSmCountKey,
        [](int& out) -> cudaError_t {
            int dev = 0, v = 0;
            if (const auto e = cudaGetDevice(&dev); e != cudaSuccess) return e;
            if (const auto e = cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev); e != cudaSuccess) return e;
            out = v;
            return cudaSuccess;
        },
        out_sms);
}

// Cached per-(context, kernel) occupancy after ensure_smem (valid when kernel has a fixed block_size & smem per template instantiation).
inline cudaError_t cached_occupancy(const void* kernel, int block_size, std::size_t smem, int& out_per_sm) {
    if (const auto e = ensure_smem(kernel, smem); e != cudaSuccess) return e;
    const void* key = reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(kernel) ^ 2U);
    return context_value(
        current_context(), key,
        [kernel, block_size, smem](int& out) -> cudaError_t {
            return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out, kernel, block_size, smem);
        },
        out_per_sm);
}

}  // namespace strix::cuda_core::launch_smem
