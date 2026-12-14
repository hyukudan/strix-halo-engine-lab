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

}  // namespace strix::cuda_core::launch_smem
