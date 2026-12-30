#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_BF16_CAST_HD __host__ __device__ __forceinline__
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#define STRIX_BF16_CAST_HD __host__ __device__ __forceinline__
#else
#define STRIX_BF16_CAST_HD inline
#endif

namespace strix::core {

STRIX_BF16_CAST_HD float bf16_to_f32(std::uint16_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(unsigned(b) << 16U);
#else
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

STRIX_BF16_CAST_HD std::uint16_t f32_to_bf16_rne(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    unsigned bits = __float_as_uint(v);
#else
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
#endif
    unsigned round_bias = 0x7fffU + ((bits >> 16U) & 1U);
    return std::uint16_t((bits + round_bias) >> 16U);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

template <int = 0>
__global__ void bf16_to_f32_kernel(const std::uint16_t *__restrict__ src, float *__restrict__ dst,
                                   std::size_t n) {
    const std::size_t idx4 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride4 = std::size_t(gridDim.x) * blockDim.x;
    const std::size_t n4 = n >> 2;
    const uint2 *s2 = reinterpret_cast<const uint2 *>(src);
    float4 *d4 = reinterpret_cast<float4 *>(dst);
    for (std::size_t i = idx4; i < n4; i += stride4) {
        const uint2 v = s2[i];
        d4[i] = make_float4(bf16_to_f32(std::uint16_t(v.x)), bf16_to_f32(std::uint16_t(v.x >> 16)),
                            bf16_to_f32(std::uint16_t(v.y)), bf16_to_f32(std::uint16_t(v.y >> 16)));
    }
    for (std::size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        dst[idx] = bf16_to_f32(src[idx]);
}

template <int = 0>
__global__ void f32_to_bf16_kernel(const float *__restrict__ src, std::uint16_t *__restrict__ dst,
                                   std::size_t n) {
    const std::size_t idx4 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride4 = std::size_t(gridDim.x) * blockDim.x;
    const std::size_t n4 = n >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(src);
    uint2 *d2 = reinterpret_cast<uint2 *>(dst);
    for (std::size_t i = idx4; i < n4; i += stride4) {
        const float4 v = s4[i];
        const unsigned b0 = f32_to_bf16_rne(v.x), b1 = f32_to_bf16_rne(v.y);
        const unsigned b2 = f32_to_bf16_rne(v.z), b3 = f32_to_bf16_rne(v.w);
        d2[i] = make_uint2(b0 | (b1 << 16U), b2 | (b3 << 16U));
    }
    for (std::size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        dst[idx] = f32_to_bf16_rne(src[idx]);
}

#endif

}  // namespace strix::core

#undef STRIX_BF16_CAST_HD
