#include "strix/core/iu4_screen_bound.hpp"

#include <array>
#include <bit>
#include <random>

namespace {
using namespace strix::core;
using strix::numeric::f16_bits::f16_bits_to_f32;

void require(bool ok) {
    if (!ok) throw std::runtime_error("IU4 screen parity failure");
}

struct Head {
    std::vector<float> x;
    std::vector<std::uint16_t> scales;
    std::vector<std::uint8_t> codes;

    Head(std::size_t n, std::size_t k)
        : x(k, 1), scales(n * k / 64), codes(n * k / 2, 0x77) {}

    float score(std::size_t r) const {
        std::array<float, 32> lanes{};
        for (std::size_t j = 0; j < x.size() / 32; ++j) {
            float partial = 0;
            for (std::size_t i = j * 32; i < j * 32 + 32; ++i) {
                const int q = (codes[(r * x.size() + i) / 2] >> (4 * (i % 2))) & 15;
                partial += static_cast<float>(q >= 8 ? q - 16 : q) * x[i];
            }
            const float d = f16_bits_to_f32(scales[r * (x.size() / 64) + j / 2]);
            lanes[j % 32] = std::fma(d, partial, lanes[j % 32]);
        }
        for (unsigned step = 16; step; step /= 2)
            for (unsigned i = 0; i < step; ++i) lanes[i] += lanes[i + step];
        return lanes[0];
    }

    ScreenedArgmax check(std::size_t seed, std::size_t capacity, std::size_t expected_calls = 0) const {
        const auto n = scales.size() / (x.size() / 64);
        float best = -iu4_screen::infinity;
        std::uint32_t id = 0, bad = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const float v = score(r);
            if (!std::isfinite(v)) bad = 1;
            else if (v > best) {
                best = v;
                id = 11 + static_cast<std::uint32_t>(r);
            }
        }
        std::size_t calls = 0;
        auto result = iu4_screen::top1(x, scales, seed, capacity, [&](std::size_t r) {
            ++calls;
            return score(r);
        }, 11);
        require(!expected_calls || calls == expected_calls);
        require(result.pick.token == id && result.pick.status == (bad | (id ? 0U : 2U)));
        if (id) require(std::bit_cast<unsigned>(result.pick.value) == std::bit_cast<unsigned>(best));
        return result;
    }
};
} // namespace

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
