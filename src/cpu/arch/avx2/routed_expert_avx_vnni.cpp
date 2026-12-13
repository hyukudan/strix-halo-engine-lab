#if defined(_M_X64) || defined(__AVXVNNI__)
#include "cpu/arch/x86/routed_expert.hpp"

namespace strix::cpu::arch::avx2 {
namespace {
struct Vnni {
    static constexpr bool biased = true;
    template <bool>
    static STRIX_X86_INLINE __m256i product(__m256i w, __m256i x) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, x);
    }
};
}  // namespace

const expert::detail::Kernels* vnni_kernels() noexcept {
    static constexpr auto table = expert::detail::RowKernels<x86::Rows<x86::Narrow<Vnni>>>::table("avx2+vnni");
    return &table;
}

}  // namespace strix::cpu::arch::avx2
#elif defined(__x86_64__)
#include "cpu/core/routed_expert_kernels.hpp"
namespace strix::cpu::arch::avx2 {
const expert::detail::Kernels* vnni_kernels() noexcept { return nullptr; }
}
#endif
