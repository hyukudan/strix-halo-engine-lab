#include "strix/hip/core/iu4_col_sparse_wide.cuh"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <random>
#include <vector>

namespace wide = strix::core::iu4_retile::col_wide;

static int check_width(unsigned k) {
    namespace col = strix::core::iu4_retile::col;
    namespace half_bits = strix::numeric::f16_bits;
    constexpr unsigned n = 67; // include a partial output wave
    const unsigned groups = k / 64;
    std::mt19937 rng(1362);
    std::vector<std::uint8_t> src(n * (k / 2 + groups * 2)), dst(wide::bytes(n, k));
    auto *scales = reinterpret_cast<std::uint16_t *>(src.data() + n * k / 2);
    for (unsigned i = 0; i < n * k / 2; ++i) src[i] = static_cast<std::uint8_t>(rng());
    for (unsigned i = 0; i < n * groups; ++i)
        scales[i] = half_bits::f32_to_f16_bits(float(1 + rng() % 999) / 3100.f);
    for (unsigned r = 0; r < n; ++r)
        for (unsigned g = 0; g < groups; ++g)
            col::build_group(src.data(), dst.data(), n, r, g, k);

    std::vector<float> x(k);
    for (unsigned pct : {0U, 50U, 80U, 100U}) {
        for (unsigned i = 0; i < k; ++i)
            x[i] = i < (k * pct + 50) / 100 ? (i % 2 ? -0.f : 0.f) : float(1 + rng() % 999) / 117.f;
        for (unsigned trial = 0; trial < 2; ++trial) {
            if (trial) std::shuffle(x.begin(), x.end(), rng);
            for (unsigned r = 0; r < n; ++r) {
                // Dense row-major reference, same eight partial sums, no zero skip.
                float ref[8]{};
                for (unsigned g = 0; g < groups; ++g) {
                    float dot = 0.f;
                    for (unsigned j = g * 64; j < (g + 1) * 64; ++j) {
                        const int q = (src[r * k / 2 + j / 2] >> (4 * (j % 2))) & 15;
                        dot = std::fma(x[j], float(q < 8 ? q : q - 16), dot);
                    }
                    ref[g % 8] = std::fma(half_bits::f16_bits_to_f32(scales[r * groups + g]), dot, ref[g % 8]);
                }
                float expected = 0.f, actual = 0.f;
                for (unsigned w = 0; w < 8; ++w) {
                    expected += ref[w];
                    actual += col::partial(dst.data(), x.data(), n, r, w, k);
                }
                if (std::bit_cast<unsigned>(expected) != std::bit_cast<unsigned>(actual)) {
                    std::printf("Mismatch at %u%% trial %u row %u\n", pct, trial, r);
                    return 1;
                }
            }
        }
        std::printf("PASS K=%u %u%% zeros, clustered and shuffled\n", k, pct);
    }
    return 0;
}

int main() {
    static_assert(!wide::bytes(0, 64) && !wide::bytes(1, 0) && !wide::bytes(1, 65));
    static_assert(!wide::bytes(UINT32_MAX, UINT32_MAX - 63U));
    static_assert(wide::bytes(67, 4096) == strix::core::iu4_retile::col::bytes(67));
    static_assert(wide::bytes(3072, 12288) == 38928384);
    for (unsigned k : {64U, 576U, 4096U, 12288U})
        if (check_width(k)) return 1;
    return 0;
}
