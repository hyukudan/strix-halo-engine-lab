#include "strix/core/moe_wave32_gemv.cuh"
#include "strix/core/moe_wave32_plan.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace strix::core::moe_wave32;
using Byte = std::uint8_t;

static float reference(const Byte *codes, const Byte *scales, const float *x, unsigned blocks) {
    constexpr float lut[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                             -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    std::array<float, 32> sums{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned b = lane; b < blocks; b += 32) {
            float dot = 0.f;
            for (unsigned w = 0; w < 16; w += 4) {
                for (unsigned i = w; i < w + 4; ++i)
                    dot = std::fma(lut[codes[b * 16 + i] & 15], x[b * 32 + i], dot);
                for (unsigned i = w; i < w + 4; ++i)
                    dot = std::fma(lut[codes[b * 16 + i] >> 4], x[b * 32 + 16 + i], dot);
            }
            sums[lane] += std::ldexp(dot, int(scales[b]) - 127);
        }
    }
    for (unsigned mask = 16; mask; mask >>= 1) {
        const auto old = sums;
        for (unsigned i = 0; i < 32; ++i) sums[i] += old[i ^ mask];
    }
    return sums[0];
}

static void check(unsigned k, unsigned remaining, unsigned seed) {
    const unsigned rows = Plan::make(k, remaining, Layout::quarters).value().rows();
    const unsigned blocks = k / 32;
    std::vector<Byte> codes(rows * blocks * 16), scales(rows * blocks);
    std::vector<float> x(k);
    std::mt19937 rng(seed);
    for (auto &c : codes) c = static_cast<Byte>(rng());
    for (auto &e : scales) e = static_cast<Byte>(100 + rng() % 55);
    for (unsigned i = 0; i < k; ++i) {
        if (seed == 0) x[i] = i % 2 ? -0.f : 0.f;
        else x[i] = std::ldexp(static_cast<float>(int(rng() % 200001) - 100000), int(rng() % 31) - 25);
    }
    std::array<float, 5> out{};
    out.fill(-0.f);
    assert(gemv(codes.data(), scales.data(), x.data(), out.data(), k, remaining, 0));
    for (unsigned r = 0; r < out.size(); ++r) {
        const float expected = r < rows ? reference(codes.data() + r * blocks * 16,
                                                   scales.data() + r * blocks, x.data(), blocks) : -0.f;
        assert(std::bit_cast<std::uint32_t>(out[r]) == std::bit_cast<std::uint32_t>(expected));
    }
}

int main() {
    for (unsigned k : {0u, 31u, 769u})
        assert(!gemv(nullptr, nullptr, nullptr, nullptr, k, 4, 0));
    assert(!gemv(nullptr, nullptr, nullptr, nullptr, 768, 0, 0));
    for (unsigned k : {32u, 224u, 288u, 768u, 1056u, 1536u, 3072u, 4096u})
        for (unsigned rows = 1; rows <= 5; ++rows)
            for (unsigned seed = 0; seed < 12; ++seed) check(k, rows, seed);
}
