#pragma once
#include <hip/hip_runtime.h>
namespace strix::moe_core {
// Decode four E2M1 nibbles as signed bytes in half units.
static __device__ __forceinline__ int b17_e2m1_bytes(unsigned nibbles) {
    const unsigned index = nibbles & 0x07070707U, negative = ((nibbles >> 3U) & 0x01010101U) * 0xffU;
    const unsigned positive_values = __builtin_amdgcn_perm(0x0c080604U, 0x03020100U, index);
    const unsigned negative_values = __builtin_amdgcn_perm(0xf4f8fafcU, 0xfdfeff00U, index);
    return static_cast<int>((positive_values & ~negative) | (negative_values & negative));
}
}
