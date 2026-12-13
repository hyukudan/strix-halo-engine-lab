#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(disable : 4752)
#define STRIX_WIDEN_TARGET(isa) __declspec(noinline)
#else
#define STRIX_WIDEN_TARGET(isa) __attribute__((target(isa)))
#endif

namespace strix::cpu::arch::x86 {

STRIX_WIDEN_TARGET("avx2")
void bf16x8(const std::uint8_t* src, float* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; i += 8) {
        const auto halfwords = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i));
        const auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(halfwords), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(bits));
    }
}

STRIX_WIDEN_TARGET("avx512f")
void bf16x16(const std::uint8_t* src, float* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; i += 16) {
        const auto halfwords = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i));
        const auto bits = _mm512_slli_epi32(_mm512_cvtepu16_epi32(halfwords), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(bits));
    }
}

}  // namespace strix::cpu::arch::x86
