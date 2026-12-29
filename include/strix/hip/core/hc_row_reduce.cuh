#pragma once

#include "core/act_q8_1.cuh"

namespace strix::hip::core::hc {

// Only lanes 0..7 contribute to lane zero after the first two XORs.
// Keep both additions (signed zero and NaNs), elide the padding shuffles.
__device__ __forceinline__ float sum_eight_partials(float v) {
    v += 0.f;
    v += 0.f;
#pragma unroll
    for (int d = 4; d; d >>= 1)
        v += strix::core::act_q8_1::warp_xor32(v, d);
    return v;
}

// One 256-thread row, wave32. Scratch must remain private to this
// reduction until block exit: there is no trailing block barrier.
template<bool Pair>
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

    // Repeat wave zero's padded XOR tree in every wave. Broadcast its
    // lane zero to preserve operand order even for non-finite inputs.
    a = sum_eight_partials(sa[lane & 7U]);
    if constexpr (Pair) b = sum_eight_partials(sb[lane & 7U]);
    a = __shfl(a, 0, 32);
    if constexpr (Pair) b = __shfl(b, 0, 32);
}

} // namespace strix::hip::core::hc
