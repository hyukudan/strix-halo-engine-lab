#include "cpu/core/q8_product.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#pragma warning(disable : 4752)
#pragma fp_contract(off)
#endif

#include "cpu/arch/x86/rot_lut.hpp"

namespace strix::cpu::arch::avx2 {
namespace {
struct SignedDot {
    static SignedDot from_bytes(__m256i v) noexcept {
        return {_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1))};
    }
    __m256i lo, hi;
    static SignedDot load(const std::int8_t* p) noexcept {
        return from_bytes(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    }
    static int product(SignedDot w, SignedDot x) noexcept {
        const auto v = _mm256_add_epi32(_mm256_madd_epi16(w.lo, x.lo), _mm256_madd_epi16(w.hi, x.hi));
        const auto four = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        const auto two = _mm_add_epi32(four, _mm_srli_si128(four, 8));
        return _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_srli_si128(two, 4)));
    }
};
}  // namespace

void rot_lut(const weight::rot_lut::PackMatrix& w, const weight::rot_lut::ActivationPack& a, std::span<float> out) {
    detail::rot_lut_product<x86::RotLut<SignedDot>>(w, a, out);
}

void q8(const Q8a8View& v, const Stream&) { detail::q8_tree32<SignedDot>(v); }
}  // namespace strix::cpu::arch::avx2
#endif
