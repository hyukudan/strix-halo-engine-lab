#if defined(_M_X64) || defined(__AVX512VNNI__)
#include "cpu/arch/x86/routed_expert.hpp"

namespace strix::cpu::arch::avx512 {
namespace {
struct Vnni {
    static constexpr bool biased = true;
    using Pair = __m512i;

    static STRIX_X86_INLINE Pair pack(__m256i lo, __m256i hi) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    }

    // One ZMM instruction processes two adjacent groups. Keep each group separate
    // until its float scale has been applied. The i64x4 extract requires only F.
    template <bool>
    static STRIX_X86_INLINE __m128i dot4(Pair a, Pair b, const std::int8_t* x) {
        const auto lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), a, _mm512_loadu_si512(x));
        const auto hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), b, _mm512_loadu_si512(x + 64));
        return x86::reduce4(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1),
                            _mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
    }
};
}  // namespace

const expert::detail::Kernels* vnni_kernels() noexcept {
    static constexpr auto table = expert::detail::RowKernels<x86::Rows<Vnni>>::table("avx512+vnni");
    return &table;
}

}  // namespace strix::cpu::arch::avx512
#elif defined(__x86_64__)
#include "cpu/core/routed_expert_kernels.hpp"
namespace strix::cpu::arch::avx512 {
const expert::detail::Kernels* vnni_kernels() noexcept { return nullptr; }
}
#endif
