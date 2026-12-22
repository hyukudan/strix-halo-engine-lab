#pragma once
// Bitwise BF16/FP16 <-> FP32 scalar device helpers (RNE rounding).

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace strix::cuda::core {

__device__ __forceinline__ float dev_bf16_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_bf16_rne(float f) {
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    }
    const unsigned lsb = (u >> 16U) & 1U;
    return static_cast<std::uint16_t>((u + 0x7fffU + lsb) >> 16U);
}

__device__ __forceinline__ float dev_f16_to_f32(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ std::uint16_t dev_f32_to_f16_rne(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

}  // namespace strix::cuda::core
