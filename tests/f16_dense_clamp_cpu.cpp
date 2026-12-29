// CPU replay of a wave32 exchange. Compile with Clang C++20 and -Isrc.
#include "core/f16_dense_clamp.hpp"
#include <cstdio>
#include <cstring>

using Pack = unsigned __attribute__((ext_vector_type(4)));

template <class T>
bool check(unsigned rows, unsigned alive, unsigned limit, unsigned shift, float clamp) {
    constexpr unsigned stride = 144;
    alignas(16) T expected[32 * 192 + 8], actual[32 * 192 + 8];
    std::memset(expected, 0xa5, sizeof(expected));
    std::memset(actual, 0xa5, sizeof(actual));
    unsigned seed = 1234567;
    for (unsigned row = 0; row < rows; row += 16) {
        for (unsigned col = 0; col < limit; col += 16) {
            float acc[32][8], sent[32][8]{};
            for (unsigned l = 0; l < 32; ++l) {
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned r = row + 2 * j + l / 16, c = col + l % 16;
                    seed = seed * 1664525U + 1013904223U;
                    const float cases[] = {-0.0f, 0.0f, 1.0f + 0x1p-11f, 1.0f + 3 * 0x1p-11f,
                                           -1.0f - 0x1p-11f, 0x1p-25f, 65520.f, -10000.f};
                    float v = l < 8 ? cases[(l + j) % 8] : float(seed >> 8) * 0x1p-17f - 64.f;
                    acc[l][j] = c < alive ? v : NAN;
                    if (r >= rows || c >= limit) continue;
                    if (c >= alive) v = 0.f;
                    else if (clamp >= 0.f) {
                        v = fmaxf(v, 0.f);
                        if (clamp > 0.f) v = clamp * tanhf(v / clamp);
                        v *= v;
                    }
                    const unsigned offset = sizeof(T) == 2 ? (c / 64 * rows + r) * 64 + c % 64 : r * stride + c;
                    expected[shift + offset] = static_cast<T>(v);
                }
            }
            // First collect the source registers, then replay each XOR shuffle.
            for (unsigned pass = 0; pass < 2; ++pass)
                for (unsigned l = 0; l < 32; ++l)
                    strix::core::f16_dense_tall::store_clamp_fragment<T, Pack>(
                        actual + shift, stride, pass ? rows : 0, alive, limit, col + l % 16, row, l,
                        clamp, acc[l], [&](float v, unsigned mask) {
                            if (!pass) sent[l][mask] = v;
                            return sent[l ^ mask][mask];
                        });
        }
    }
    return std::memcmp(expected, actual, sizeof(actual)) == 0;
}

int main() {
    const unsigned heights[] = {1, 7, 16, 19, 32};
    const float clamps[] = {-1.f, 0.f, 0.125f, 7.f};
    for (unsigned rows : heights)
        for (float clamp : clamps)
            for (unsigned shift = 0; shift < 2; ++shift)
                for (unsigned n = 0; n <= 129; ++n)
                    if (!check<_Float16>(rows, n, n, shift, clamp) ||
                        !check<_Float16>(rows, n, 136, shift, clamp) ||
                        !check<float>(rows, n, n, shift, clamp)) {
                        std::printf("Mismatch rows=%u clamp=%g shift=%u n=%u\n", rows, double(clamp), shift, n);
                        return 1;
                    }
    std::puts("PASS 15600 clamp fragment cases");
}
