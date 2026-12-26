#pragma once
#include "strix/tier/shadow_probe.hpp"
#include <hip/hip_runtime.h>

namespace strix::hip::core {
// One block, one lane per route. Preserve the export's fixed promise.
// Duplicate padding is deduplicated by the landing service. With no
// candidates an out-of-range advice record is dropped before lookup.
static __global__ void shadow_advice(unsigned* ids, const float* weights, unsigned rows,
                                      unsigned k, const volatile unsigned char* tiers, unsigned width) {
    const unsigned i = threadIdx.x;
    const unsigned id = ids[i];
    __shared__ unsigned first;
    if (!i) first = rows * k;
    __syncthreads();
    const bool keep = id < width && tiers[id] == 2 &&
        ::strix::tier::ShadowProbePolicy::confident(ids, weights, rows, k, i);
    if (keep) atomicMin(&first, i);
    __syncthreads();
    const unsigned pad = first == rows * k ? ~0U : ids[first];
    __syncthreads();
    if (!keep) ids[i] = pad;
}
}  // namespace strix::hip::core
