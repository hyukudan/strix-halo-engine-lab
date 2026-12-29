#include "strix/hip/core/f32_to_x16_fast.cuh"
#include "strix/numeric/f16_bits.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#endif

using strix::core::f16_dense_tall::TileRne4;
using strix::numeric::f16_bits::f32_to_f16_bits;

static std::uint16_t convert(float x) {
#if defined(__FLT16_MANT_DIG__)
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
#elif defined(_MSC_VER) && defined(_M_X64)
    static const bool f16c = [] {
        int regs[4]{};
        __cpuid(regs, 1);
        return (regs[2] & 0x38000000) == 0x38000000 && (_xgetbv(0) & 6) == 6;
    }();
    if (f16c) return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0)));
    return f32_to_f16_bits(x);
#else
    return f32_to_f16_bits(x);
#endif
}

int main() {
    struct Quad { float x, y, z, w; };
    struct Pair { std::uint16_t lo, hi; };
    constexpr unsigned rows = 17, width = 192;
    std::vector<float> x(rows * width);
    std::vector<std::uint16_t> out(rows * width, 0xffffU);
    for (unsigned i = 0; i < rows * width; ++i) x[i] = float(int(i) - 1600);
    const float edges[] = {0.f, -0.f, 0x1p-24f, -0x1p-24f, 0x1p-25f, -0x1p-25f,
                           0x1.8p-24f, 0x1.ffcp-15f, 0x1.002p0f, 0x1.006p0f,
                           65504.f, 65519.f, 65520.f, -65520.f, INFINITY, -INFINITY};
    constexpr std::uint16_t expected[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x0000, 0x8000, 0x0002, 0x0400,
        0x3c00, 0x3c02, 0x7bff, 0x7bff, 0x7c00, 0xfc00, 0x7c00, 0xfc00};
    unsigned index = 0;
    for (float v : edges) x[index++] = v;
    for (unsigned g = 0; g < width / 64; ++g)
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned lane = 0; lane < 16; ++lane) {
                const auto [i, j] = TileRne4::offsets(r, g, lane, rows, width);
                if (i + 3 >= x.size() || j + 3 >= out.size()) return 1;
                Pair p[2];
                TileRne4::pack(p, Quad{x[i], x[i+1], x[i+2], x[i+3]}, convert);
                out[j] = p[0].lo;
                out[j+1] = p[0].hi;
                out[j+2] = p[1].lo;
                out[j+3] = p[1].hi;
            }
    for (unsigned i = 0; i < index; ++i)
        if (out[i] != expected[i]) return 3;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < width; ++k)
            if (out[(k / 64 * rows + r) * 64 + k % 64] != f32_to_f16_bits(x[r * width + k])) return 2;
}
