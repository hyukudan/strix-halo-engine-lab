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
template <bool B17>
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
                    const auto c = static_cast<std::uint8_t>(codes[index * (B17 ? 17 : 16) + byte] >> (4 * half));
                    dot = ::fmaf(weight::scalar_float::e2m1(c), a, dot);
                }
            }
            if (active) {
                const float scaled = dot * weight::scalar_float::e8m0(scales[index * (B17 ? 17 : 1)]);
                partial[q] += scaled;
            }
        }
    }
    // Logical XOR 16 then 8, retaining the low octet of the butterfly.
    return (partial[0] + partial[2]) + (partial[1] + partial[3]);
}

} // namespace detail

STRIX_MOE_W32_HD float squared_relu(float v, float clamp) {
    if (clamp >= 0.f) {
        v = ::fmaxf(v, 0.f);
        if (clamp > 0.f) v = clamp * ::tanhf(v / clamp);
        v *= v;
    }
    return v;
}

// One converged wave32 per tile. Pass lane in [0,32), uniform dimensions,
// and tile-relative pointers. Each row has K/32 consecutive 16-byte code
// blocks and a separate E8M0 byte per block. Use strict FP, contraction off.
// Host callers evaluate all lanes at once with lane=0. Invalid shapes leave
// output untouched. The caller admits wave32 and supplies valid storage.
// For B17 pass scales at block start and codes one byte later.
template <bool B17 = false, bool Activate = false>
STRIX_MOE_W32_HD bool gemv(const std::uint8_t *codes, const std::uint8_t *scales,
                           const float *x, float *out, unsigned k, unsigned remaining,
                           unsigned lane, float clamp = -1.f) {
    if (!k || k % 32 || !remaining) return false;
    const unsigned rows = remaining < 4 ? remaining : 4;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (warpSize != 32) return false;
    float v = detail::lane_sum<B17>(codes, scales, x, k / 32, rows, lane);
    for (int mask = 4; mask; mask >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
        v += __shfl_xor(v, mask, 8);
#else
        v += __shfl_xor_sync(0xffffffffU, v, mask, 8);
#endif
    }
    if (lane % 8 == 0 && lane / 8 < rows) out[lane / 8] = Activate ? squared_relu(v, clamp) : v;
#else
    if (lane != 0) return false;
    for (unsigned r = 0; r < rows; ++r) {
        float v[8]{};
        for (unsigned s = 0; s < 8; ++s)
            v[s] = detail::lane_sum<B17>(codes, scales, x, k / 32, rows, 8 * r + s);
        for (unsigned mask = 4; mask; mask >>= 1)
            for (unsigned s = 0; s < mask; ++s) v[s] += v[s + mask];
        out[r] = Activate ? squared_relu(v[0], clamp) : v[0];
    }
#endif
    return true;
}

// Up shares one input across top_k slots. Down consumes each slot separately.
template <unsigned K, bool Up>
STRIX_MOE_W32_HD void compact_tile(const std::uint8_t *weights, const unsigned *ids,
                                   const float *x, float *out, unsigned rows, unsigned slot,
                                   unsigned first, unsigned lane, unsigned top_k, float clamp) {
    if (first >= rows) return;
    const auto *tile = weights + (std::size_t{ids[slot]} * rows + first) * (K / 32 * 17);
    gemv<true, Up>(tile + 1, tile, x + std::size_t{Up ? slot / top_k : slot} * K,
                   out + std::size_t{slot} * rows + first, K, rows - first, lane, clamp);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template <unsigned K, bool Up>
__global__ void compact_b17_kernel(const std::uint8_t *weights, const unsigned *ids,
                                   const float *x, float *out, unsigned rows,
                                   unsigned top_k = 1, float clamp = -1.f) {
    const unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 4;
    compact_tile<K, Up>(weights, ids, x, out, rows, blockIdx.y, first, threadIdx.x % 32, top_k, clamp);
}
#endif

} // namespace strix::core::moe_wave32

#undef STRIX_MOE_W32_HD
