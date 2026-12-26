#pragma once

#include "strix/spec/marginal_miss_cutter.hpp"

namespace strix::cuda::core {

// One warp per layer, ordered on the export stream. Each lane owns a word
// of physical expert IDs. Include warm IDs in seen even if readiness changes.
template<class Ready>
__global__ void marginal_miss_shadow(const unsigned* ids, unsigned rows, unsigned k, unsigned experts,
                                     Ready ready, spec::MarginalMissCutter::Shadow* result) {
    const unsigned lane = threadIdx.x;
    for (unsigned base = 0; base < experts; base += 1024U) {
        const unsigned word = base / 32U + lane;
        unsigned seen = 0;
        for (unsigned d = 0; d < rows; ++d) {
            unsigned cold = 0;
            for (unsigned j = 0; j < k; ++j) {
                const unsigned id = ids[d * k + j];
                if (id >= experts || id / 32U != word) continue;
                const unsigned bit = 1U << (id % 32U);
                if (!(seen & bit) && ready(id) < 0) cold |= bit;
                seen |= bit;
            }
            unsigned count = __popc(cold);
            for (int delta = 16; delta; delta /= 2) count += __shfl_down_sync(0xffffffffU, count, delta);
            if (!lane) result->cold[d] += count;
        }
    }
    if (!lane) {
        result->rows = rows;
        result->suggested = spec::MarginalMissCutter::width(*result);
    }
}

} // namespace strix::cuda::core
