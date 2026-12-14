#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/rot_lut325_a8_device.hpp"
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
// The signed levels of the integer walk, sixteen bytes in two words.
struct Bytes16 { unsigned long long lo, hi; };
constexpr Bytes16 signed_table(const std::array<std::int8_t, 16>& levels) {
    Bytes16 t{};
    for (unsigned i = 0; i < 8; ++i) {
        t.lo |= static_cast<unsigned long long>(static_cast<std::uint8_t>(levels[i])) << (8 * i);
        t.hi |= static_cast<unsigned long long>(static_cast<std::uint8_t>(levels[8 + i])) << (8 * i);
    }
    return t;
}
inline constexpr auto kXLevels = signed_table(rl::kX);
inline constexpr auto kYLevels = signed_table(rl::kY);

// Each half-warp owns one copy of both codebooks in registers. A lane
// holds one level per coordinate. Shuffles address the two 16-lane
// subgroups independently, including repeated or divergent selectors.
struct Warp32 {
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
    // Four nibbles, one per byte, to their four signed level bytes.
    template <bool Y>
    __device__ static __forceinline__ unsigned levels(unsigned nibbles) {
        constexpr auto t = Y ? kYLevels : kXLevels;
        unsigned out = 0;
        #pragma unroll
        for (unsigned j = 0; j < 32; j += 8) {
            const unsigned n = (nibbles >> j) & 15U;
            out |= static_cast<unsigned>(((n & 8U ? t.hi : t.lo) >> (8U * (n & 7U))) & 255U) << j;
        }
        return out;
    }
    __device__ static __forceinline__ int dot4(unsigned levels, unsigned codes, int sum) {
        #pragma unroll
        for (unsigned j = 0; j < 32; j += 8)
            sum += static_cast<int>(static_cast<signed char>(levels >> j)) * static_cast<int>(static_cast<signed char>(codes >> j));
        return sum;
    }
};

struct Runtime {
    using Grid = dim3;
    using Error = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr Error invalid = cudaErrorInvalidValue, success = cudaSuccess;
    static Error last_error() { return cudaGetLastError(); }
};

}  // namespace strix::cuda::core::rot_lut325
