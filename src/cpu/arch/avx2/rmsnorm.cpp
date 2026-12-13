#include "cpu/core/rmsnorm.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#pragma warning(disable : 4752)
#pragma fp_contract(off)
#endif

namespace strix::cpu::arch::avx2 {
namespace {
struct F32 {
    static constexpr unsigned width = 8;
    static __m256 load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
    static __m256 broadcast(float x) { return _mm256_set1_ps(x); }
    static __m256 fma(__m256 a, __m256 b, __m256 c) { return _mm256_fmadd_ps(a, b, c); }
    static __m256 mul(__m256 a, __m256 b) { return _mm256_mul_ps(a, b); }
};
}  // namespace

void norm(const float* x, const float* w, unsigned n, float eps, float* y, unsigned rows, const Stream&) {
    detail::rmsnorm<F32>(x, w, n, eps, y, rows);
}
}  // namespace strix::cpu::arch::avx2
#endif
