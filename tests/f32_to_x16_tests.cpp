#include "strix/hip/core/f32_to_x16_fast.cuh"
#include "strix/numeric/f16_bits.hpp"

#include <bit>
#include <cmath>
#include <cstring>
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
    for (unsigned i = 0; i < rows * width; ++i) x[i] = float(int(i) - 1600);
    const float edges[] = {0.f, -0.f, 0x1p-24f, -0x1p-24f, 0x1p-25f, -0x1p-25f,
                           0x1.8p-24f, 0x1.ffcp-15f, 0x1.002p0f, 0x1.006p0f,
                           65504.f, 65519.f, 65520.f, -65520.f, INFINITY, -INFINITY};
    constexpr std::uint16_t expected[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x0000, 0x8000, 0x0002, 0x0400,
        0x3c00, 0x3c02, 0x7bff, 0x7bff, 0x7c00, 0xfc00, 0x7c00, 0xfc00};
    unsigned index = 0;
    for (float v : edges) x[index++] = v;
    x[index] = std::bit_cast<float>(0x7fc12345U);
    x[index + 1] = std::bit_cast<float>(0xff801234U);
    unsigned map[rows]{};
    for (unsigned r = 0; r < rows; ++r) map[r] = (rows - r) % rows;
    map[rows - 1] = 0; // Duplicate the special values in the partial block.
    alignas(16) float src[rows * width + 4];
    alignas(16) std::uint16_t dst[rows * width + 16];
    for (unsigned a = 0; a < 4; ++a)
        for (unsigned b = 0; b < 4; ++b)
            for (bool gather : {false, true}) {
                std::memcpy(src + a, x.data(), x.size() * sizeof(float));
                for (auto& h : dst) h = 0xffffU;
                auto* out = dst + 4 + b;
                for (unsigned g = 0; g < width / 64; ++g)
                    for (unsigned r = 0; r < 32; ++r)
                        for (unsigned lane = 0; lane < 16; ++lane)
                            TileRne4::copy_lane<Pair, Quad>(src + a, out, rows, width, r, g, lane,
                                                           gather ? map : nullptr, convert);
                for (unsigned i = 0; i < index; ++i)
                    if (out[i] != expected[i]) return 3;
                for (unsigned r = 0; r < rows; ++r)
                    for (unsigned k = 0; k < width; ++k) {
                        const float v = x[(gather ? map[r] : r) * width + k];
                        const auto ref = std::isnan(v) ? convert(v) : f32_to_f16_bits(v);
                        if (out[(k / 64 * rows + r) * 64 + k % 64] != ref) return 2;
                    }
                for (unsigned i = 0; i < 4 + b; ++i)
                    if (dst[i] != 0xffffU) return 4;
                for (unsigned i = 4 + b + rows * width; i < rows * width + 16; ++i)
                    if (dst[i] != 0xffffU) return 5;
            }
}
