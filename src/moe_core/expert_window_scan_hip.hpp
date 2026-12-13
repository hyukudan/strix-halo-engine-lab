#pragma once
#include <hip/hip_runtime.h>
#include "moe_core/device_grouped_plan.hpp"

namespace strix::moe_core {
template<unsigned Experts, unsigned Keep = ~0U>
__device__ __forceinline__ unsigned scan_expert_masks(const unsigned* masks, unsigned* starts, unsigned* totals) {
    constexpr unsigned waves = (Experts + 31U) / 32U;
    const unsigned i = threadIdx.x;
    // Scan (unique experts, assignments) as two packed 16-bit integers.
    // The entire window has at most 256 of either, so there is no carry.
    for (unsigned e = i; e < waves * 32U; e += blockDim.x) {
        const unsigned count = e < Experts ? static_cast<unsigned>(__popc(masks[e] & Keep)) : 0U;
        const auto sum = core::ordered_reduce::wave_inclusive_scan(count ? 65536U + count : 0U, i % 32U);
        if (e < Experts) starts[e] = sum;
        if (i % 32U == 31U) totals[e / 32U] = sum;
    }
    __syncthreads();
    if (!i) {
        unsigned sum = 0;
        for (unsigned w = 0; w < waves; ++w) {
            const unsigned next = sum + totals[w];
            totals[w] = sum;
            sum = next;
        }
        totals[waves] = sum;
    }
    __syncthreads();
    return totals[waves];
}

// Shared expert mask and inclusive (tile count, slot count) scan.
// The caller supplies CTA-local scratch and launches one block of 256.
template<unsigned MaxRows, unsigned TopK, unsigned Experts>
__device__ __forceinline__ unsigned scan_window(device_grouped::Args a, unsigned* masks, unsigned* starts,
                                                unsigned* totals, unsigned& invalid) {
    const unsigned i = threadIdx.x, n = a.rows * TopK;
    for (unsigned e = i; e < Experts; e += blockDim.x) masks[e] = 0;
    if (!i) invalid = 0;
    __syncthreads();
    const unsigned id = i < n ? a.ids[i] : 0U;
    const unsigned row = i / TopK;
    const unsigned bit = 1U << (row % MaxRows);
    if (i < n) {
        if (id >= Experts || a.route_status[row] || !isfinite(a.weights[i]))
            atomicOr(&invalid, 1U);
        else if (atomicOr(&masks[id], bit) & bit)
            atomicOr(&invalid, 1U);
    }
    __syncthreads();
    return scan_expert_masks<Experts>(masks, starts, totals);
}

} // namespace strix::moe_core
