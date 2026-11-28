#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core {

// Q8_0 load-time transcode. The destination is one aligned 34-byte block.
__device__ __forceinline__ void encode_q8_0(const float (&v)[32], std::uint8_t* out) {
    float amax = 0.0F;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const float d = __fdiv_rn(amax, 127.0F);
    const float id = d != 0.0F ? __fdiv_rn(1.0F, d) : 0.0F;
    // Store the raw half in one operation. Splitting __half_as_ushort into bytes
    // can be lowered to a numeric half->u8 conversion, destroying the low byte.
    // cudaMalloc is aligned and every Q8_0 group starts at an even 34-byte stride.
    *reinterpret_cast<__half*>(out) = __float2half_rn(d);
    for (int j = 0; j < 32; ++j) out[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(__fmul_rn(v[j], id))));
}

}  // namespace strix::cuda::core
