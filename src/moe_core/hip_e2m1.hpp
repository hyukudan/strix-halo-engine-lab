#pragma once
#include <hip/hip_runtime.h>

namespace strix::moe_core {
// Four low nibbles, one per byte. The dot product uses twice E2M1 so
// every magnitude is integral. Sign bit 3 selects byte j+4 instead of j
// in the final permute. Both encodings of zero select an integer zero.
__device__ __forceinline__ int e2m1_bytes(unsigned nibbles) {
    const unsigned index = nibbles & 0x07070707U;
    const unsigned positive = __builtin_amdgcn_perm(0x0c080604U, 0x03020100U, index);
    const unsigned negative = __builtin_amdgcn_perm(0xf4f8fafcU, 0xfdfeff00U, index);
    const unsigned select = 0x03020100U | ((nibbles & 0x08080808U) >> 1U);
    return static_cast<int>(__builtin_amdgcn_perm(negative, positive, select));
}
} // namespace strix::moe_core
