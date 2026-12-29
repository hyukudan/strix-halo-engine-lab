#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "strix/weight/formats/scalar_float.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_W32_HD __host__ __device__ __forceinline__
#else
#define STRIX_MOE_W32_HD inline
#endif

namespace strix::core::moe_wave32 {
namespace detail {

// Only the first octet reads x. Even masked rows and missing blocks
// participate in every shuffle. Host evaluation reads the source directly.
STRIX_MOE_W32_HD float activation(const float *x, unsigned i, unsigned lane, bool valid) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float value = lane < 8 && valid ? x[i] : 0.f;
    const int source = static_cast<int>(lane % 8);
#if defined(__HIP_DEVICE_COMPILE__)
    return __shfl(value, source, 32);
#else
    return __shfl_sync(0xffffffffU, value, source, 32);
#endif
#else
    (void)lane;
    return valid ? x[i] : 0.f;
#endif
}

// Plan::quarters. Each physical lane owns logical lanes s, s+8, s+16,
// s+24. Keep their chains separate across successive 32-block stripes.
STRIX_MOE_W32_HD float lane_sum(const std::uint8_t *codes, const std::uint8_t *scales,
                                const float *x, unsigned blocks, unsigned rows, unsigned lane) {
    const unsigned row = lane / 8;
    float partial[4]{};
    for (unsigned base = 0; base < blocks; base += 32) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned q = 0; q < 4; ++q) {
            if (base + 8 * q >= blocks) break;
            const unsigned b = base + 8 * q + lane % 8;
            const bool active = row < rows && b < blocks;
            const std::size_t index = std::size_t{row} * blocks + b;
            float dot = 0.f;
            // Each packed word contributes four low then four high nibbles.
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned byte = (j / 8) * 4 + j % 4;
                const unsigned half = (j / 4) % 2;
                const float a = activation(x, b * 32 + byte + 16 * half, lane, b < blocks);
                if (active) {
                    const auto c = static_cast<std::uint8_t>(codes[index * 16 + byte] >> (4 * half));
                    dot = ::fmaf(weight::scalar_float::e2m1(c), a, dot);
                }
            }
            if (active) {
                const float scaled = dot * weight::scalar_float::e8m0(scales[index]);
                partial[q] += scaled;
            }
        }
    }
    // Logical XOR 16 then 8, retaining the low octet of the butterfly.
    return (partial[0] + partial[2]) + (partial[1] + partial[3]);
}

} // namespace detail

// One converged wave32 per tile. Pass lane in [0,32), uniform dimensions,
// and tile-relative pointers. Each row has K/32 consecutive 16-byte code
// blocks and a separate E8M0 byte per block. Use strict FP, contraction off.
// Host callers evaluate all lanes at once with lane=0. Invalid shapes leave
// output untouched. The caller admits wave32 and supplies valid storage.
STRIX_MOE_W32_HD bool gemv(const std::uint8_t *codes, const std::uint8_t *scales,
                           const float *x, float *out, unsigned k, unsigned remaining,
                           unsigned lane) {
    if (!k || k % 32 || !remaining) return false;
    const unsigned rows = remaining < 4 ? remaining : 4;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (warpSize != 32) return false;
    float v = detail::lane_sum(codes, scales, x, k / 32, rows, lane);
    for (int mask = 4; mask; mask >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
        v += __shfl_xor(v, mask, 8);
#else
        v += __shfl_xor_sync(0xffffffffU, v, mask, 8);
#endif
    }
    if (lane % 8 == 0 && lane / 8 < rows) out[lane / 8] = v;
#else
    if (lane != 0) return false;
    for (unsigned r = 0; r < rows; ++r) {
        float v[8]{};
        for (unsigned s = 0; s < 8; ++s)
            v[s] = detail::lane_sum(codes, scales, x, k / 32, rows, 8 * r + s);
        for (unsigned mask = 4; mask; mask >>= 1)
            for (unsigned s = 0; s < mask; ++s) v[s] += v[s + mask];
        out[r] = v[0];
    }
#endif
    return true;
}

} // namespace strix::core::moe_wave32

#undef STRIX_MOE_W32_HD
