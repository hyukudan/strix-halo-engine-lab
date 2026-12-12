#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/rot_lut325_device.hpp"

namespace strix::cuda::core::rot_lut325 {
namespace rl = strix::core::rot_lut325;

struct Words { unsigned a, b, c, d; };
constexpr Words table(const std::array<std::int8_t, 16>& levels) {
    const auto word = [&](unsigned base) {
        unsigned value = 0;
        for (unsigned j = 0; j < 4; ++j)
            value |= static_cast<unsigned>(128 + levels[base + j]) << (8 * j);
        return value;
    };
    return {word(0), word(4), word(8), word(12)};
}
inline constexpr auto kXTable = table(rl::kX);
inline constexpr auto kYTable = table(rl::kY);

// Each half-warp owns one copy of both codebooks in registers. A lane
// holds one level per coordinate. Shuffles address the two 16-lane
// subgroups independently, including repeated or divergent selectors.
struct Warp32 {
    using Error = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr Error invalid = cudaErrorInvalidValue, success = cudaSuccess;
    static Error last_error() { return cudaGetLastError(); }

    float x, y;
    __device__ static __forceinline__ float entry(Words t, unsigned lane) {
        const unsigned u = __byte_perm(lane & 8U ? t.c : t.a, lane & 8U ? t.d : t.b, lane & 7U);
        return static_cast<float>(static_cast<int>(u & 255U) - 128);
    }
    __device__ explicit Warp32(unsigned lane) : x(entry(kXTable, lane)), y(entry(kYTable, lane)) {}
    __device__ static __forceinline__ unsigned uniform_panel(unsigned v) { return v; }
    template <unsigned D>
    __device__ static __forceinline__ float peer(float v) {
        return __shfl_xor_sync(0xffffffffU, v, D);
    }
    __device__ static __forceinline__ float widen(unsigned bits) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    }
    template <bool Y>
    __device__ __forceinline__ float4 lookup(unsigned codes, float scale) const {
        const float level = Y ? y : x;
        return make_float4(__shfl_sync(0xffffffffU, level, static_cast<int>(codes & 15U), 16) * scale,
                           __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 8U) & 15U), 16) * scale,
                           __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 16U) & 15U), 16) * scale,
                           __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 24U) & 15U), 16) * scale);
    }
};

}  // namespace strix::cuda::core::rot_lut325
