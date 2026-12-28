#include "strix/attn/dosa_page_bounds.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using namespace strix::attn::dosa;
using Heads = std::array<Key, 4>;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("DSA page bound violated");
}

template<class T>
static void verify(std::span<const Key> keys, const Heads& queries) {
    constexpr std::array<float, 4> weights{1, 0.25f, -0.5f, 0.75f};
    const auto page = build<T>(keys);
    const float combined = upper_bound(page, queries, weights);
    std::array<float, 4> bounds{};
    for (std::size_t h = 0; h < queries.size(); ++h)
        bounds[h] = upper_bound(page, queries[h]);

    for (const auto& k : keys) {
        double score = 0;
        for (std::size_t h = 0; h < queries.size(); ++h) {
            double dot = 0;
            for (std::size_t d = 0; d < k.size(); ++d)
                dot += static_cast<double>(queries[h][d]) * k[d];
            check(std::max(0.0, dot) <= bounds[h]);
            score += weights[h] * std::max(0.0, dot);
        }
        check(score <= combined);
    }
}

int main() {
    std::array<Key, page_tokens> keys{};
    Heads queries{};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-4, 4);
    for (int i = 0; i < 128; ++i) {
        for (auto& k : keys)
            for (auto& x : k) x = sample(rng);
        for (auto& q : queries)
            for (auto& x : q) x = sample(rng);
        const auto page = std::span(keys).first(1 + i % page_tokens);
        verify<float>(page, queries);
        verify<std::uint16_t>(page, queries);
    }

    // Tight box with opposite signs, half midpoints, underflow and overflow.
    const std::array<Key, 1> one{{{1.00048828125f, -1.00048828125f, 0x1p-30f,
                                   -0x1p-30f, 70000, -70000}}};
    const auto half = build<std::uint16_t>(one);
    check(half[0].lo == 0x3c00 && half[0].hi == 0x3c01);
    check(half[1].lo == 0xbc01 && half[1].hi == 0xbc00);
    check(half[2].hi == 1 && half[3].lo == 0x8001);
    check(half[4].lo == 0x7bff && half[4].hi == 0x7c00);
    check(half[5].lo == 0xfc00 && half[5].hi == 0xfbff);
    check(upper_bound(half, Key{1, -1}) == 2.001953125f);
    check(upper_bound(half, Key{-1, 1}) == 0);

    const std::array<Key, 1> ones{{{1, 1, 1}}};
    check(upper_bound(build(ones), Key{1, 0x1p-60f, -1}) >= 0x1p-60f);
    std::puts("PASS: FP16 and FP32 page bounds, single and weighted heads");
}
