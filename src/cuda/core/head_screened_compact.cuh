#pragma once
#include <cuda_runtime.h>

namespace strix::cuda::core::head_screened {
// Order-preserving key of a finite or infinite float (larger value -> larger key); 0 is below every key.
__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000U) != 0U ? ~b : (b | 0x80000000U);
}
__device__ __forceinline__ float key_value(unsigned k) {
    return __uint_as_float((k & 0x80000000U) != 0U ? (k & 0x7fffffffU) : ~k);
}

// All lanes participate. Overflow is handled by the caller's full-row replay.
__device__ __forceinline__ void append_candidate(bool hit, unsigned i, unsigned capacity, unsigned* ids, unsigned* count) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned mask = __ballot_sync(0xffffffffU, hit);
    if (mask == 0U) return;
    const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(mask))) - 1U;
    unsigned first = 0U;
    if (lane == leader) first = atomicAdd(count, static_cast<unsigned>(__popc(mask)));
    first = __shfl_sync(0xffffffffU, first, static_cast<int>(leader));
    const unsigned slot = first + static_cast<unsigned>(__popc(mask & ((1U << lane) - 1U)));
    if (hit && slot < capacity) ids[slot] = i;
}
}  // namespace strix::cuda::core::head_screened
