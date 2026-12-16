#pragma once
#include <cuda_runtime.h>

namespace strix::cuda::core {
// Preserve invalid indices for the downstream route validator.
template<class T>
__global__ void gather_indices(const T* table, const unsigned* ids, T* out, unsigned count, unsigned limit) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        out[i] = ids[i] < limit ? table[ids[i]] : static_cast<T>(ids[i]);
}

// One block builds the physical union. Bit limit is the invalid-ID sentinel.
__global__ void gather_index_set(const unsigned* table, const unsigned* ids, unsigned* bits,
                                 unsigned count, unsigned limit) {
    for (unsigned i = threadIdx.x; i <= limit / 32; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const unsigned id = ids[i] < limit ? table[ids[i]] : limit;
        const unsigned bit = id < limit ? id : limit;
        atomicOr(bits + bit / 32, 1U << (bit % 32));
    }
}
}  // namespace strix::cuda::core
