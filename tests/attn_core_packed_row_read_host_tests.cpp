// Host test: packed_row::load8 returns exactly the scalar per-column read (bf16 -> float, +0 past Width).
#include "attn_core/packed_row_read.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
float scalar(const std::uint16_t* row, unsigned d, unsigned width) {
    if (d >= width) return 0.0F;
    const std::uint32_t u = std::uint32_t{row[d]} << 16U;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <unsigned Width>
int check(unsigned positions) {
    constexpr unsigned dim = 768U;
    alignas(16) std::vector<std::uint16_t> cache(std::size_t{positions} * Width + 8U);
    std::uint32_t x = 12345U;
    for (auto& h : cache) { x = x * 1664525U + 1013904223U; h = std::uint16_t(x >> 13U); }  // includes NaN / inf / subnormal patterns
    int bad = 0;
    for (unsigned pos = 0; pos < positions; ++pos)
        for (unsigned lane = 0; lane < 32U; ++lane)
            for (unsigned c = 0; c < dim / 32U; c += 8U) {
                const unsigned column = lane * (dim / 32U) + c;
                float v[8];
                strix::attn_core::packed_row::load8<Width>(cache.data() + std::size_t{pos} * Width, column, v);
                for (unsigned i = 0; i < 8U; ++i) {
                    const float want = scalar(cache.data() + std::size_t{pos} * Width, column + i, Width);
                    if (std::memcmp(&want, &v[i], 4) != 0) ++bad;
                }
            }
    return bad;
}
}  // namespace

int main() {
    const int bad = check<576U>(64U) + check<512U>(16U) + check<768U>(8U);
    std::printf("packed_row_read: %d mismatches\n", bad);
    return bad == 0 ? 0 : 1;
}
