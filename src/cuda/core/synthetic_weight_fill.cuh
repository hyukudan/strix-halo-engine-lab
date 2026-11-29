#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::cuda::core::synthetic_weights {

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float urand(std::uint64_t seed, std::uint64_t idx) {
    const std::uint64_t h = mix64(seed ^ mix64(idx));
    return static_cast<float>(static_cast<std::int32_t>(h >> 40)) * (1.0f / 8388608.0f) - 1.0f;  // exact in float: 24-bit / 2^23 - 1
}

static __global__ void fill_bf16_kernel(std::uint16_t* p, std::uint64_t n, std::uint64_t seed, float base, float amp) {
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x)
        p[i] = __bfloat16_as_ushort(__float2bfloat16_rn(base + amp * urand(seed, i)));
}
static __global__ void fill_f32_kernel(float* p, std::uint64_t n, std::uint64_t seed, float base, float amp) {
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x)
        p[i] = base + amp * urand(seed, i);
}
// q8_0: block = {f16 d, int8 q[32]}; value ~ amp * u: q = round(127 * u), d = amp / 127 (x (0.75 + 0.25 u2) per block).
static __global__ void fill_q8_kernel(unsigned char* p, std::uint64_t nblocks, std::uint64_t seed, float amp) {
    for (std::uint64_t b = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; b < nblocks;
         b += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        unsigned char* q = p + b * 34;
        const float d = amp / 127.0f * (0.75f + 0.25f * urand(seed ^ 0x5555ull, b));
        const std::uint16_t hb = __half_as_ushort(__float2half_rn(d));
        q[0] = static_cast<unsigned char>(hb & 0xFF);
        q[1] = static_cast<unsigned char>(hb >> 8);
        for (int j = 0; j < 32; ++j) q[2 + j] = static_cast<unsigned char>(static_cast<std::int8_t>(std::lrintf(127.0f * urand(seed, b * 32 + j))));
    }
}

}  // namespace strix::cuda::core::synthetic_weights
