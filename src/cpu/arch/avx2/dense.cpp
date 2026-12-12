#include "cpu/core/chunk16_reduce.hpp"
#include "cpu/core/dense_tile.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

#if defined(_MSC_VER)
#pragma warning(disable : 4752)  // Explicit intrinsics, reached only through the ISA dispatcher.
__declspec(noinline)
#endif
float strix::cpu::detail::chunk16_avx2(const float* weights, const float* input, std::uint32_t width) noexcept {
    return chunk16_reduce(weights, input, width, [](const float* w, const float* x, float* products) {
        _mm256_storeu_ps(products, _mm256_mul_ps(_mm256_loadu_ps(w), _mm256_loadu_ps(x)));
        _mm256_storeu_ps(products + 8, _mm256_mul_ps(_mm256_loadu_ps(w + 8), _mm256_loadu_ps(x + 8)));
    });
}

namespace strix::cpu::detail {
namespace {
struct F32x8 {
    using Vector = __m256;
    static constexpr unsigned lanes = 8;
    struct Columns { Vector a, b, c, d; };

    static Vector load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, Vector v) { _mm256_storeu_ps(p, v); }
    static Vector broadcast(float x) { return _mm256_set1_ps(x); }
    static Vector fma(Vector w, Vector x, Vector sum) { return _mm256_fmadd_ps(w, x, sum); }
    static Vector mul(Vector a, Vector b) { return _mm256_mul_ps(a, b); }
    static Vector add(Vector a, Vector b) { return _mm256_add_ps(a, b); }

    static Columns columns(const float* w, std::size_t stride) {
        const auto pair = [=](unsigned i) {
            return _mm256_set_m128(_mm_loadu_ps(w + (i + 4) * stride), _mm_loadu_ps(w + i * stride));
        };
        const auto a = pair(0), b = pair(1), c = pair(2), d = pair(3);
        const auto ab = _mm256_unpacklo_ps(a, b), cd = _mm256_unpacklo_ps(c, d);
        const auto ef = _mm256_unpackhi_ps(a, b), gh = _mm256_unpackhi_ps(c, d);
        return {_mm256_shuffle_ps(ab, cd, 0x44), _mm256_shuffle_ps(ab, cd, 0xee),
                _mm256_shuffle_ps(ef, gh, 0x44), _mm256_shuffle_ps(ef, gh, 0xee)};
    }
};
}  // namespace

void chunk16_tile_avx2(const float* weights, const float* input, std::uint32_t width, float* out) noexcept {
    chunk16_tile<F32x8>(weights, input, width, out);
}


void ordered_matvec_avx2(const float* weights, const float* input, std::size_t width, float* out,
                         std::size_t outputs) noexcept {
    std::size_t row = 0;
    for (; row + 8 <= outputs; row += 8)
        ordered_tile<F32x8>(weights + row * width, input, width, out + row);
    for (; row + 4 <= outputs; row += 4) {
        const auto* w = weights + row * width;
        auto a = _mm_setzero_ps(), b = a, c = a, d = a;
        for (std::size_t k = 0; k < width; ++k) {
            const auto x = _mm_load_ss(input + k);
            a = _mm_fmadd_ss(_mm_load_ss(w + k), x, a);
            b = _mm_fmadd_ss(_mm_load_ss(w + width + k), x, b);
            c = _mm_fmadd_ss(_mm_load_ss(w + 2 * width + k), x, c);
            d = _mm_fmadd_ss(_mm_load_ss(w + 3 * width + k), x, d);
        }
        _mm_store_ss(out + row, a);
        _mm_store_ss(out + row + 1, b);
        _mm_store_ss(out + row + 2, c);
        _mm_store_ss(out + row + 3, d);
    }
    for (; row < outputs; ++row) {
        auto sum = _mm_setzero_ps();
        for (std::size_t k = 0; k < width; ++k)
            sum = _mm_fmadd_ss(_mm_load_ss(weights + row * width + k), _mm_load_ss(input + k), sum);
        _mm_store_ss(out + row, sum);
    }
}

void ordered_dot8_avx2(const float* weights, const float* inputs, std::size_t width, float* out) noexcept {
    ordered_batch<F32x8, 1>(weights, inputs, width, out);
}

void ordered_dot8x4_avx2(const float* weights, const float* inputs, std::size_t width, float* out) noexcept {
    ordered_batch<F32x8, 4>(weights, inputs, width, out);
}

} // namespace strix::cpu::detail
#endif
