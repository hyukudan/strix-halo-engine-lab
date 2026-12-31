#pragma once

namespace strix::attn_core::idx {
// Both indexer schedules reuse each key fragment across two 16-row queries.
// Policies choose which operand resides in LDS and how to issue the MMA.
template<class Accumulator, class Query, class Key, class Multiply>
__device__ __forceinline__ void score_fragment(Accumulator (&out)[2], Query query, Key key, Multiply multiply) {
#pragma unroll
    for (unsigned step = 0; step < 128 / 16; ++step) {
        const auto b = key(step);
#pragma unroll
        for (unsigned f = 0; f < 2; ++f)
            out[f] = multiply(query(f, step), b, out[f]);
    }
}
} // namespace strix::attn_core::idx
