#pragma once

namespace strix::exec {

// Capture after the head's last write. Each row consumes one token per replay.
// The host must reseed both arrays whenever the slot mapping changes.
static __global__ void advance_decode_slots(const unsigned *__restrict__ winners,
                                            unsigned *__restrict__ tokens,
                                            unsigned *__restrict__ positions, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width) {
        tokens[row] = winners[row];
        ++positions[row];
    }
}

} // namespace strix::exec
