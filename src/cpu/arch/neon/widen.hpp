#pragma once

#include "cpu/arch/neon/intrinsics.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::cpu::arch::neon {

// Little-endian file bytes. Interleaving a zero halfword first gives the
// exact FP32 bit pattern, including signaling NaNs and signed subnormals.
inline void bf16x8(const std::uint8_t* src, float* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; i += 8) {
        const auto words = vreinterpretq_u16_u8(vld1q_u8(src + 2 * i));
        const auto bits = vzipq_u16(vdupq_n_u16(0), words);
        vst1q_f32(dst + i, vreinterpretq_f32_u16(bits.val[0]));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u16(bits.val[1]));
    }
}

// IEEE half has a different exponent bias. Construct the special encodings
// and subnormals explicitly to match ieee_half::decode even for NaN payloads.
inline float32x4_t half4(uint16x4_t src) noexcept {
    const auto v = vmovl_u16(src);
    const auto sign = vandq_u32(vshlq_n_u32(v, 16), vdupq_n_u32(0x80000000U));
    const auto mag = vandq_u32(v, vdupq_n_u32(0x7fff));
    const auto normal = vshlq_n_u32(vaddq_u32(mag, vdupq_n_u32(112U << 10)), 13);
    const auto special = vshlq_n_u32(vaddq_u32(mag, vdupq_n_u32(224U << 10)), 13);
    const auto small = vreinterpretq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(mag), 0x1p-24F));
    const auto large = vbslq_u32(vcgeq_u32(mag, vdupq_n_u32(0x7c00)), special, normal);
    const auto bits = vbslq_u32(vcltq_u32(mag, vdupq_n_u32(0x0400)), small, large);
    return vreinterpretq_f32_u32(vorrq_u32(bits, sign));
}

}  // namespace strix::cpu::arch::neon
