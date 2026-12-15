#pragma once
#include <cuda_runtime.h>

namespace strix::cuda::core {
// Preserve invalid indices for the downstream route validator.
template<class T>
__global__ void gather_indices(const T* table, const unsigned* ids, T* out, unsigned count, unsigned limit) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        out[i] = ids[i] < limit ? table[ids[i]] : static_cast<T>(ids[i]);
}
}  // namespace strix::cuda::core
