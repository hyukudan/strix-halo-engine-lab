#include "cpu/core/chunk16_reduce.hpp"
#include "cpu/core/dense_tile.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

#if defined(_MSC_VER)
#pragma warning(disable : 4752)  // Explicit intrinsics, reached only through the ISA dispatcher.
__declspec(noinline)
#endif
float strix::cpu::detail::chunk16_avx512(const float* weights, const float* input, std::uint32_t width) noexcept {
    return chunk16_reduce(weights, input, width, [](const float* w, const float* x, float* products) {
        _mm512_storeu_ps(products, _mm512_mul_ps(_mm512_loadu_ps(w), _mm512_loadu_ps(x)));
    });
}

namespace strix::cpu::detail {
namespace {
struct F32x16 {
    using Vector = __m512;
    static constexpr unsigned lanes = 16;
    struct Columns { Vector a, b, c, d; };

    static Vector load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, Vector v) { _mm512_storeu_ps(p, v); }
    static Vector broadcast(float x) { return _mm512_set1_ps(x); }
    static Vector mul(Vector a, Vector b) { return _mm512_mul_ps(a, b); }
    static Vector add(Vector a, Vector b) { return _mm512_add_ps(a, b); }

    static Columns columns(const float* w, std::size_t stride) {
        const auto stripe = [=](unsigned i) {
            auto v = _mm512_castps128_ps512(_mm_loadu_ps(w + i * stride));
            v = _mm512_insertf32x4(v, _mm_loadu_ps(w + (i + 4) * stride), 1);
            v = _mm512_insertf32x4(v, _mm_loadu_ps(w + (i + 8) * stride), 2);
            return _mm512_insertf32x4(v, _mm_loadu_ps(w + (i + 12) * stride), 3);
        };
        const auto a = stripe(0), b = stripe(1), c = stripe(2), d = stripe(3);
        const auto ab = _mm512_unpacklo_ps(a, b), cd = _mm512_unpacklo_ps(c, d);
        const auto ef = _mm512_unpackhi_ps(a, b), gh = _mm512_unpackhi_ps(c, d);
        return {_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee),
                _mm512_shuffle_ps(ef, gh, 0x44), _mm512_shuffle_ps(ef, gh, 0xee)};
    }
};
}  // namespace

void chunk16_tile_avx512(const float* weights, const float* input, std::uint32_t width, float* out) noexcept {
    chunk16_tile<F32x16>(weights, input, width, out);
}

}  // namespace strix::cpu::detail
#endif
