#pragma once

#include "cpu/core/isa.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(STRIX_SP_X86_SIMD)
namespace strix::cpu::arch::x86 {
void bf16x8(const std::uint8_t* src, float* dst, std::size_t n) noexcept;
void bf16x16(const std::uint8_t* src, float* dst, std::size_t n) noexcept;
}
#elif defined(STRIX_SP_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#include "cpu/arch/neon/widen.hpp"
#endif

namespace strix::cpu {

// Inputs are unaligned little-endian BF16 file bytes. This is a bitwise
// widening only. Dot products and the destination rounding policy are unchanged.
inline void widen_bf16(const std::uint8_t* src, float* dst, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(STRIX_SP_X86_SIMD)
    static const auto usable = caps();
    if (usable.avx512f && usable.avx2 && n >= 16) {
        i = n / 16 * 16;
        arch::x86::bf16x16(src, dst, i);
    } else if (usable.avx2 && n >= 8) {
        i = n / 8 * 8;
        arch::x86::bf16x8(src, dst, i);
    }
#elif defined(STRIX_SP_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    static const bool neon = caps().neon;
    if (std::endian::native == std::endian::little && neon && n >= 8) {
        i = n / 8 * 8;
        arch::neon::bf16x8(src, dst, i);
    }
#endif
    for (; i < n; ++i) {
        const auto high = std::uint32_t{src[2 * i]} | (std::uint32_t{src[2 * i + 1]} << 8);
        dst[i] = std::bit_cast<float>(high << 16);
    }
}

}  // namespace strix::cpu
