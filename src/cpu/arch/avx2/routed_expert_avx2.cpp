#if defined(_M_X64) || defined(__x86_64__)
#include "cpu/arch/x86/routed_expert.hpp"

namespace strix::cpu::arch::avx2 {
namespace {
struct Dot {
    static constexpr bool biased = false;
    template <bool Signed>
    static STRIX_X86_INLINE __m256i product(__m256i w, __m256i x) {
        if constexpr (Signed) {
            // Widen both operands. Negating an int8 activation would lose -128.
            const auto lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)),
                                               _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x)));
            const auto hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)),
                                               _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1)));
            return _mm256_add_epi32(lo, hi);
        }
        // Q4/Q5 pairs are bounded by 2 * 31 * 128, safely inside int16.
        return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
    }
};
}  // namespace

const expert::detail::Kernels* expert_kernels() noexcept {
    static constexpr auto table = expert::detail::RowKernels<x86::Rows<x86::Narrow<Dot>>>::table("avx2");
    return &table;
}

}  // namespace strix::cpu::arch::avx2
#endif
