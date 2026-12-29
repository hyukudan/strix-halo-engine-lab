#include "core/f16_dense_clamp.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

int main() {
    using namespace strix::core::f16_dense_tall;
    using Limits = std::numeric_limits<float>;
    const float edge[] = {-0.f, 0.f, -Limits::max(), Limits::max(), Limits::denorm_min(),
                          -Limits::denorm_min(), Limits::infinity(), -Limits::infinity(),
                          Limits::quiet_NaN(), -1.f, 1.f, 16.f};
    std::mt19937 rng(135);
    std::uniform_real_distribution<float> random(-128.f, 128.f);
    for (float clamp : {-1.f, -0.f, 0.f, 0.125f, 16.f, Limits::max()})
        for (unsigned shift = 0; shift < 4; ++shift)
            for (unsigned n = 0; n <= 129; ++n) {
                alignas(16) std::array<float, 144> actual, expected;
                actual.fill(-37.f);
                expected = actual;
                for (unsigned c = 0; c < n + 4; c += 4) {
#if defined(__clang__)
                    using Pack = float __attribute__((ext_vector_type(4)));
#else
                    using Pack = std::array<float, 4>;
#endif
                    Pack pack{};
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned j = c + i;
                        pack[i] = j < std::size(edge) ? edge[j] : random(rng);
                        if (j < n) expected[4 + shift + j] = clamp_relu2(pack[i], clamp);
                    }
                    store_clamp_chunk(actual.data() + 4 + shift, c, n, clamp, pack);
                }
                if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) {
                    std::printf("Mismatch n=%u shift=%u clamp=%g\n", n, shift, double(clamp));
                    return 1;
                }
            }
    std::puts("PASS 3120 IU4A4 clamp chunk cases");
}
