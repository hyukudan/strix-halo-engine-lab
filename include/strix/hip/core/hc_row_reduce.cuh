#pragma once

#include "core/act_q8_1.cuh"

namespace strix::hip::core::hc {

// One 256-thread row, wave32. Scratch must remain private to this
// reduction until block exit: there is no trailing block barrier.
template<bool Pair, bool Replicate = true>
__device__ __forceinline__ void reduce_row256(float &a, float &b, float *sa, float *sb) {
    using strix::core::act_q8_1::warp_sum32;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = threadIdx.x >> 5U;
    a = warp_sum32(a);
    if constexpr (Pair) b = warp_sum32(b);
    if (lane == 0U) {
        sa[wave] = a;
        if constexpr (Pair) sb[wave] = b;
    }
    __syncthreads();

    // With two barriers only wave zero folds the partials. Both streams
    // share the barriers, but each retains its own padded XOR tree.
    if constexpr (!Replicate) {
        if (wave == 0U) {
            a = warp_sum32(lane < 8U ? sa[lane] : 0.f);
            if constexpr (Pair) b = warp_sum32(lane < 8U ? sb[lane] : 0.f);
            if (lane == 0U) {
                sa[0] = a;
                if constexpr (Pair) sb[0] = b;
            }
        }
        __syncthreads();
        a = sa[0];
        if constexpr (Pair) b = sb[0];
        return;
    }

    // Repeat wave zero's padded XOR tree in every wave. Broadcast its
    // lane zero to preserve operand order even for non-finite inputs.
    a = warp_sum32(lane < 8U ? sa[lane] : 0.f);
    if constexpr (Pair) b = warp_sum32(lane < 8U ? sb[lane] : 0.f);
    a = __shfl(a, 0, 32);
    if constexpr (Pair) b = __shfl(b, 0, 32);
}

} // namespace strix::hip::core::hc
