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

template <unsigned K, bool Up>
static void check_compact(float clamp) {
    constexpr unsigned rows = 7, blocks = K / 32, top_k = 2;
    constexpr unsigned ids[] = {1, 0, 0, 1};
    std::vector<Byte> packed(2 * rows * blocks * 17), codes(16 * blocks), scales(blocks);
    std::vector<float> x(4 * K), out(4 * rows);
    std::mt19937 rng(K);
    for (auto &v : x) v = static_cast<float>(int(rng() % 200001) - 100000) / 100000.f;
    for (unsigned i = 0; i < packed.size(); ++i)
        packed[i] = static_cast<Byte>(i % 17 ? rng() : 115 + rng() % 14);
    for (unsigned slot = 0; slot < 4; ++slot) {
        for (unsigned first = 0; first < rows; first += 4)
            compact_tile<K, Up>(packed.data(), ids, x.data(), out.data(), rows, slot, first, 0, top_k, clamp);
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned b = 0; b < blocks; ++b) {
                const auto offset = ((ids[slot] * rows + r) * blocks + b) * 17;
                scales[b] = packed[offset];
                for (unsigned j = 0; j < 16; ++j) codes[b * 16 + j] = packed[offset + 1 + j];
            }
            float v = reference(codes.data(), scales.data(), x.data() + (Up ? slot / top_k : slot) * K, blocks);
            if (Up && clamp >= 0.f) {
                v = std::fmax(v, 0.f);
                if (clamp > 0.f) v = clamp * std::tanh(v / clamp);
                v *= v;
            }
            assert(std::bit_cast<unsigned>(v) == std::bit_cast<unsigned>(out[slot * rows + r]));
        }
    }
}

int main() {
    for (float clamp : {-1.f, 0.f, 7.f}) check_compact<768, true>(clamp);
    check_compact<4096, false>(7.f);
    for (unsigned k : {0u, 31u, 769u})
        assert(!gemv(nullptr, nullptr, nullptr, nullptr, k, 4, 0));
    assert(!gemv(nullptr, nullptr, nullptr, nullptr, 768, 0, 0));
    for (unsigned k : {32u, 224u, 288u, 768u, 1056u, 1536u, 3072u, 4096u})
        for (unsigned rows = 1; rows <= 5; ++rows)
            for (unsigned seed = 0; seed < 12; ++seed) check(k, rows, seed);
}
