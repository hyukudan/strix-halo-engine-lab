#pragma once

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "core/hip_rot_lut_a8_wmma.hpp"
#include "core/rot_lut325_a8_device.hpp"
#include "core/rot_lut325_device.hpp"
#include "core/wave_uniform.hpp"

#include <cstring>
#include <type_traits>

namespace strix::hip_rot_lut325 {
namespace rl = strix::core::rot_lut325;
namespace g32 = strix::weight::rot_lut;

// Bias signed levels into bytes, then undo the bias in one exact FMA.
// Decode four nibbles at a time with the shared register-only 16-way
// byte permute. No LDS lookup, per-workgroup table or data-dependent load.
constexpr g32::Codebook16 table(const std::array<std::int8_t, 16>& levels) {
    std::array<std::uint8_t, 16> values{};
    for (unsigned i = 0; i < 16; ++i) values[i] = static_cast<std::uint8_t>(128 + levels[i]);
    return g32::codebook16(values);
}
inline constexpr auto kXTable = table(rl::kX);
inline constexpr auto kYTable = table(rl::kY);
// The integer walk reads the signed levels themselves: a negative level
// is an entry like any other, so the bytes feed the signed 4-byte dot.
constexpr g32::Codebook16 signed_table(const std::array<std::int8_t, 16>& levels) {
    std::array<std::uint8_t, 16> values{};
    for (unsigned i = 0; i < 16; ++i) values[i] = static_cast<std::uint8_t>(levels[i]);
    return g32::codebook16(values);
}
inline constexpr auto kXLevels = signed_table(rl::kX);
inline constexpr auto kYLevels = signed_table(rl::kY);

// Eight signed bytes packed into two 32-bit words for a single-instruction v_perm_b32 decode (rot-lut225).
struct Codebook8 {
    std::uint32_t lo, hi;
};
constexpr Codebook8 table8(const std::array<std::int8_t, 8>& levels) {
    Codebook8 c{};
    for (unsigned i = 0; i < 4U; ++i) {
        c.lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(128 + levels[i])) << (8U * i);
        c.hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(128 + levels[4U + i])) << (8U * i);
    }
    return c;
}
constexpr Codebook8 signed_table8(const std::array<std::int8_t, 8>& levels) {
    Codebook8 c{};
    for (unsigned i = 0; i < 4U; ++i) {
        c.lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(levels[i])) << (8U * i);
        c.hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(levels[4U + i])) << (8U * i);
    }
    return c;
}

// The register tables of one pair format: biased bytes for the FP32 walk, signed bytes for the integer walk.
struct Tables325 {
    using Format = rl::device::Pair325;
    static constexpr auto x = kXTable, y = kYTable, x_levels = kXLevels, y_levels = kYLevels;
};

template <class Tables>
struct Wave32Of {
    using Format = typename Tables::Format;
    __device__ explicit Wave32Of(unsigned) {}
    // One panel per complete wave. Keeping this base scalar on the
    // single-input schedule leaves room for independent activation loads.
    __device__ static __forceinline__ unsigned uniform_panel(unsigned v) {
        return core::wave_uniform(v);
    }
    template <unsigned D>
    __device__ static __forceinline__ float peer(float x) {
        return hip_wave32_dpp::xor32<D, hip_wave32_dpp::DppExchange>(x);
    }
    __device__ static __forceinline__ float widen(unsigned bits) {
        return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(bits)));
    }
    template <bool Y>
    __device__ __forceinline__ float4 lookup(unsigned codes, float scale) const {
        constexpr auto lut = Y ? Tables::y : Tables::x;
        unsigned v = 0;
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(lut)>, Codebook8>) {
            v = g32::byte_select(lut.hi, lut.lo, codes & 0x07070707U);
        } else {
            v = g32::codebook16_select(lut, codes & 0x0f0f0f0fU);
        }
        const float base = -128.0F * scale;
        return make_float4(fmaf(static_cast<float>(v & 255U), scale, base),
                           fmaf(static_cast<float>((v >> 8U) & 255U), scale, base),
                           fmaf(static_cast<float>((v >> 16U) & 255U), scale, base),
                           fmaf(static_cast<float>(v >> 24U), scale, base));
    }
    // Four selectors, one per byte, to their four signed level bytes.
    template <bool Y>
    __device__ static __forceinline__ unsigned levels(unsigned nibbles) {
        constexpr auto lut = Y ? Tables::y_levels : Tables::x_levels;
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(lut)>, Codebook8>) {
            return g32::byte_select(lut.hi, lut.lo, nibbles);
        } else {
            return g32::codebook16_select(lut, nibbles);
        }
    }
    __device__ static __forceinline__ int dot4(unsigned levels, unsigned codes, int sum) {
        return STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, levels), true, __builtin_bit_cast(int, codes), sum, false);
    }
    template <class Epilogue, class Runtime>
    static typename Runtime::Error launch_wmma_a8(const rl::BasicWalkA8Launch<typename Format::Shape>& a,
                                                  typename Runtime::Stream stream) {
        return wmma::launch_wmma_walk_a8<Wave32Of<Tables>, Runtime, Epilogue>(a, stream);
    }
};
using Wave32 = Wave32Of<Tables325>;

struct Runtime {
    using Grid = dim3;
    using Error = hipError_t;
    using Stream = hipStream_t;
    static constexpr Error invalid = hipErrorInvalidValue, success = hipSuccess;
    static Error last_error() { return hipGetLastError(); }
    static unsigned multiprocessor_count() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) return 0U;
        static thread_local int cached_dev = -1;
        static thread_local unsigned cached_cu = 0U;
        if (dev == cached_dev) return cached_cu;
        int count = 0;
        if (hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || count <= 0)
            return 0U;
        cached_dev = dev;
        cached_cu = static_cast<unsigned>(count);
        return cached_cu;
    }
    static bool has_wmma_iu8() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
        static thread_local int cached_dev = -1;
        static thread_local bool cached_ok = false;
        if (dev == cached_dev) return cached_ok;
        hipDeviceProp_t prop{};
        const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx11", 5U) == 0;
        cached_dev = dev;
        cached_ok = ok;
        return ok;
    }
};

}  // namespace strix::hip_rot_lut325
