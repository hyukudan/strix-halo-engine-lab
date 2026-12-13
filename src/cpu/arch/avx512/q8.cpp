#include "cpu/core/q8_product.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#pragma warning(disable : 4752)
#pragma fp_contract(off)
#endif

#include "cpu/arch/x86/rot_lut.hpp"

namespace strix::cpu::arch::avx512 {
namespace {
struct SignedDot {
    static __m512i from_bytes(__m256i v) noexcept { return _mm512_cvtepi8_epi16(v); }
    static __m512i load(const std::int8_t* p) noexcept {
        return from_bytes(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    }
    static int product(__m512i w, __m512i x) noexcept {
        // MSVC's reduce_add_epi32 can introduce VEXTRACTI32X8 (DQ). Extract qwords
        // instead to keep this body usable with F+BW and AVX2.
        const auto v = _mm512_madd_epi16(w, x);
        const auto eight = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        const auto four = _mm_add_epi32(_mm256_castsi256_si128(eight), _mm256_extracti128_si256(eight, 1));
        const auto two = _mm_add_epi32(four, _mm_srli_si128(four, 8));
        return _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_srli_si128(two, 4)));
    }
};
}  // namespace

void rot_lut(const weight::rot_lut::PackMatrix& w, const weight::rot_lut::ActivationPack& a, std::span<float> out) {
    detail::rot_lut_product<x86::RotLut<SignedDot>>(w, a, out);
}

void q8(const Q8a8View& v, const Stream&) { detail::q8_tree32<SignedDot>(v); }
}  // namespace strix::cpu::arch::avx512
#endif
