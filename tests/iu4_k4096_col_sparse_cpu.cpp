#include "strix/hip/core/iu4_k4096_col_sparse.cuh"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    namespace col = strix::core::iu4_retile::col;
    namespace half_bits = strix::numeric::f16_bits;
    constexpr unsigned n = 67, k = 4096; // include a partial output wave
    std::mt19937 rng(1362);
    std::vector<std::uint8_t> src(n * (k / 2 + 128)), dst(col::bytes(n));
    auto *scales = reinterpret_cast<std::uint16_t *>(src.data() + n * k / 2);
    for (unsigned i = 0; i < n * k / 2; ++i) src[i] = static_cast<std::uint8_t>(rng());
    for (unsigned i = 0; i < n * 64; ++i)
        scales[i] = half_bits::f32_to_f16_bits(float(1 + rng() % 999) / 3100.f);
    for (unsigned r = 0; r < n; ++r)
        for (unsigned g = 0; g < 64; ++g)
            col::build_group(src.data(), dst.data(), n, r, g);

    std::vector<float> x(k);
    for (unsigned pct : {0U, 50U, 80U, 100U}) {
        for (unsigned i = 0; i < k; ++i)
            x[i] = i < (k * pct + 50) / 100 ? (i % 2 ? -0.f : 0.f) : float(1 + rng() % 999) / 117.f;
        for (unsigned trial = 0; trial < 2; ++trial) {
            if (trial) std::shuffle(x.begin(), x.end(), rng);
            for (unsigned r = 0; r < n; ++r) {
                // Dense row-major reference, same eight partial sums, no zero skip.
                float ref[8]{};
                for (unsigned g = 0; g < 64; ++g) {
                    float dot = 0.f;
                    for (unsigned j = g * 64; j < (g + 1) * 64; ++j) {
                        const int q = (src[r * k / 2 + j / 2] >> (4 * (j % 2))) & 15;
                        dot = std::fma(x[j], float(q < 8 ? q : q - 16), dot);
                    }
                    ref[g % 8] = std::fma(half_bits::f16_bits_to_f32(scales[r * 64 + g]), dot, ref[g % 8]);
                }
                float expected = 0.f, actual = 0.f;
                for (unsigned w = 0; w < 8; ++w) {
                    expected += ref[w];
                    actual += col::partial(dst.data(), x.data(), n, r, w);
                }
                if (std::bit_cast<unsigned>(expected) != std::bit_cast<unsigned>(actual)) {
                    std::printf("Mismatch at %u%% trial %u row %u\n", pct, trial, r);
                    return 1;
                }
            }
        }
        std::printf("PASS %u%% zeros, clustered and shuffled\n", pct);
    }
}
