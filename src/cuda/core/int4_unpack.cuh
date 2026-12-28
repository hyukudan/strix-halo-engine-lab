#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::int4_detail {

// Fuses (a & b) | c into a single SM LOP3.LUT (0xEA = (A & B) | C) instruction.
__device__ __forceinline__ std::uint32_t lop3_and_or(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Unpacks 8 offset-8 4-bit nibbles (q = nibble - 8 in [-8, +7]) to exact FP32 via shifted IEEE binary32 magic bias.
// Nibbles 0..3 stay in place inside `packed` and nibbles 4..6 inside `packed >> 16`, using exponent 2^(23 - 4*lane)
// so (exp | (word & (0xF << 4*lane))) - (2^(23 - 4*lane) + 8) == float(nib - 8) bitwise-exact for all nib in [0, 15]:
//   lane 0 (bits  3:0 ): (0x4B000000 | (w & 0x000F)) - 8388616.0F  (2^23 + 8)
//   lane 1 (bits  7:4 ): (0x49000000 | (w & 0x00F0)) -  524296.0F  (2^19 + 8)
//   lane 2 (bits 11:8 ): (0x47000000 | (w & 0x0F00)) -   32776.0F  (2^15 + 8)
//   lane 3 (bits 15:12): (0x45000000 | (w & 0xF000)) -    2056.0F  (2^11 + 8)
// Nibble 7 uses (0x4B000000 | (packed >> 28)) which lowers to a single LEA.HI without waiting on `hi`.
// Cuts SM120a SASS unpack from 29 instructions/word to 17 instructions/word (1 SHF + 7 LOP3 + 1 LEA.HI + 8 FADD).
__device__ __forceinline__ void unpack8_nibble_f32(std::uint32_t packed, float (&q)[8]) {
    const std::uint32_t hi = packed >> 16U;
    q[0] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x0000000FU, 0x4B000000U)), 8388616.0F);
    q[1] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x000000F0U, 0x49000000U)), 524296.0F);
    q[2] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x00000F00U, 0x47000000U)), 32776.0F);
    q[3] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x0000F000U, 0x45000000U)), 2056.0F);
    q[4] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x0000000FU, 0x4B000000U)), 8388616.0F);
    q[5] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x000000F0U, 0x49000000U)), 524296.0F);
    q[6] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x00000F00U, 0x47000000U)), 32776.0F);
    q[7] = __fsub_rn(__uint_as_float(0x4B000000U | (packed >> 28U)), 8388616.0F);
}

__device__ __forceinline__ float dot8_preunpacked(const float (&q)[8], float4 x0, float4 x1) {
    float s = __fmul_rn(q[0], x0.x);
    s = __fmaf_rn(q[1], x0.y, s);
    s = __fmaf_rn(q[2], x0.z, s);
    s = __fmaf_rn(q[3], x0.w, s);
    s = __fmaf_rn(q[4], x1.x, s);
    s = __fmaf_rn(q[5], x1.y, s);
    s = __fmaf_rn(q[6], x1.z, s);
    s = __fmaf_rn(q[7], x1.w, s);
    return s;
}

// Unpacks 8 offset-8 4-bit nibbles (q = nibble - 8 in [-8, +7]) and dots against 8 FP32 activations.
__device__ __forceinline__ float dot8_nibble_f32(std::uint32_t packed, float4 x0, float4 x1) {
    float q[8];
    unpack8_nibble_f32(packed, q);
    return dot8_preunpacked(q, x0, x1);
}

}  // namespace strix::cuda::core::int4_detail
