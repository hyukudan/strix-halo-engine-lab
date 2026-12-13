#include "cpu/core/rmsnorm.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#pragma warning(disable : 4752)
#pragma fp_contract(off)
#endif

namespace strix::cpu::arch::avx512 {
namespace {
struct F32 {
    static constexpr unsigned width = 16;
    static __m512 load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, __m512 v) { _mm512_storeu_ps(p, v); }
    static __m512 broadcast(float x) { return _mm512_set1_ps(x); }
    static __m512 fma(__m512 a, __m512 b, __m512 c) { return _mm512_fmadd_ps(a, b, c); }
    static __m512 mul(__m512 a, __m512 b) { return _mm512_mul_ps(a, b); }
};
}  // namespace

void norm(const float* x, const float* w, unsigned n, float eps, float* y, unsigned rows, const Stream&) {
    detail::rmsnorm<F32>(x, w, n, eps, y, rows);
}
}  // namespace strix::cpu::arch::avx512
#endif
