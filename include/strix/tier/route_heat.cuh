#pragma once

namespace strix::tier {
// Integer demand mass, one unit per routed occurrence. Predictions never
// enter this stream. Both backends pass global IDs before rank filtering.
static __global__ void record_heat(const unsigned* ids, unsigned n, unsigned width, unsigned long long* heat) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] < width) atomicAdd(heat + ids[i], 1ULL);
}
} // namespace strix::tier
