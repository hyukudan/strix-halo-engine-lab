#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace strix::cuda::core::dense {

__device__ __forceinline__ float cuda_f16_bits_to_f32(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float4 cuda_decode_i8x4(std::uint32_t packed) {
    return make_float4(
        float(static_cast<std::int8_t>(packed)),
        float(static_cast<std::int8_t>(packed >> 8U)),
        float(static_cast<std::int8_t>(packed >> 16U)),
        float(static_cast<std::int8_t>(packed >> 24U)));
}

// Separate FP16 scales. Codes and destination require 8 and 16 byte alignment respectively.
// 4 threads per 32-weight Q8_0 block: each thread reads 8 int8 (uint2) and stores 8 BF16 (uint4) coalesced.
[[maybe_unused]] static __global__ void dequant_q8_0_soa_to_bf16_cuda_kernel(const std::int8_t *__restrict__ codes,
                                                     const std::uint16_t *__restrict__ scales,
                                                     std::uint16_t *__restrict__ dst,
                                                     size_t n_blocks) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = tid >> 2U;
    if (b >= n_blocks) return;
    const float d = cuda_f16_bits_to_f32(__ldg(scales + b));
    const uint2 cv = __ldg(reinterpret_cast<const uint2 *>(codes) + tid);
    const float4 f0 = cuda_decode_i8x4(cv.x);
    const float4 f1 = cuda_decode_i8x4(cv.y);
    uint4 ov;
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(d * f0.x, d * f0.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(d * f0.z, d * f0.w));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(d * f1.x, d * f1.y));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(d * f1.z, d * f1.w));
    ov.x = *reinterpret_cast<const std::uint32_t *>(&b0);
    ov.y = *reinterpret_cast<const std::uint32_t *>(&b1);
    ov.z = *reinterpret_cast<const std::uint32_t *>(&b2);
    ov.w = *reinterpret_cast<const std::uint32_t *>(&b3);
    reinterpret_cast<uint4 *>(dst)[tid] = ov;
}

}  // namespace strix::cuda::core::dense
