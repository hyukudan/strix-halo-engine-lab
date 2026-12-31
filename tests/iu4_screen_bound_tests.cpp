#include "iu4_screen_fixture.hpp"

int main() {
    Head h(64, 64);
    h.scales[40] = 0x3c00;
    require(h.check(40, 1, 1).fallback == ScreenFallback::none);
    h.scales[3] = 0x3c00;
    require(h.check(40, 64).pick.token == 14);
    require(h.check(40, 1, 64).fallback == ScreenFallback::overflow);
    h.scales[3] = 0xfbff;
    std::fill_n(h.codes.begin() + 96, 32, 0x88);
    require(h.check(40, 2, 2).pick.token == 14);
    h.scales[1] = 0x7c00;
    require(h.check(40, 64, 64).fallback == ScreenFallback::invalid_bounds);
    h.scales[1] = 0;
    h.x[0] = std::numeric_limits<float>::max();
    require(h.check(40, 64, 64).fallback == ScreenFallback::invalid_bounds);
    h.x.assign(64, 0);
    require(h.check(40, 64).pick.token == 11);

    std::mt19937 rng(1729);
    constexpr std::uint16_t extremes[]{0, 0x8000, 1, 0x8001, 0x7bff, 0xfbff, 0x3c00, 0xbc00};
    for (unsigned k : {64U, 128U, 3072U}) {
        Head a(37, k);
        for (unsigned trial = 0; trial < 128; ++trial) {
            for (auto& v : a.x) v = std::uniform_real_distribution<float>(-2, 2)(rng);
            for (auto& c : a.codes) c = static_cast<std::uint8_t>(rng());
            for (auto& d : a.scales)
                d = trial % 2 ? extremes[rng() % 8] : static_cast<std::uint16_t>(rng() % 0x7c00);
            a.check(rng() % 37, 37);
            // Random weak rows and one aligned seed. Every other row must
            // be excluded using scales alone, including at the full width.
            for (auto& d : a.scales) d = static_cast<std::uint16_t>(rng() % 0x3000);
            std::fill_n(a.scales.begin(), k / 64, 0x3c00);
            for (unsigned i = 0; i < k; i += 2)
                a.codes[i / 2] = static_cast<std::uint8_t>(
                    (a.x[i] < 0 ? 8 : 7) | (a.x[i + 1] < 0 ? 0x80 : 0x70));
            require(a.check(0, 1, 1).fallback == ScreenFallback::none);
        }
    }
}
