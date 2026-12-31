#include "core/scatter256_tree.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>

namespace {
using Wave = std::array<float, 32>;
using Row = std::array<float, 256>;

// Use the same FP instruction for both trees. Independently optimized
// additions can swap two NaN payloads even under strict host FP settings.
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
float ordered_add(float left, float right) { return left + right; }

struct HostWave {
    mutable unsigned exchanges = 0;

    Wave select(unsigned bit, const Wave& lower, const Wave& upper) const {
        Wave out{};
        for (unsigned i = 0; i < 32; ++i) out[i] = (i & bit) ? upper[i] : lower[i];
        return out;
    }
    template <unsigned D>
    Wave exchange(const Wave& v) const {
        ++exchanges;
        Wave out{};
        for (unsigned i = 0; i < 32; ++i) out[i] = v[i ^ D];
        return out;
    }
    Wave add(const Wave& left, const Wave& right) const {
        Wave out{};
        for (unsigned i = 0; i < 32; ++i) out[i] = ordered_add(left[i], right[i]);
        return out;
    }
};

bool check(Row row) {
    Wave v[8]{};
    for (unsigned t = 0; t < 256; ++t) v[t % 8][t / 8] = row[t];
    HostWave wave;
    strix::core::scatter256_tree(v, wave);

    // Independent block-tree reference for virtual256_tree.
    for (unsigned stride = 128; stride; stride >>= 1)
        for (unsigned t = 0; t < stride; ++t) row[t] = ordered_add(row[t], row[t + stride]);
    const auto expected = std::bit_cast<std::uint32_t>(row[0]);
    const auto actual = std::bit_cast<std::uint32_t>(v[0][0]);
    if (expected == actual && wave.exchanges == 12) return true;
    std::fprintf(stderr, "expected %08x, got %08x (%u exchanges)\n", expected, actual, wave.exchanges);
    return false;
}
}  // namespace

int main() {
    Row row{};
    if (!check(row)) return 1;
    row.fill(-0.0F);
    if (!check(row)) return 1;
    for (float& x : row) {
        x = 0.0F;
        if (!check(row)) return 1;
        x = -0.0F;
    }
    constexpr std::uint32_t edges[] = {0, 0x80000000U, 1, 0x80000001U, 0x7f7fffffU, 0xff7fffffU,
        0x7f800000U, 0xff800000U, 0x7fc00001U, 0xffc00042U};
    for (auto bits : edges) {
        row.fill(std::bit_cast<float>(bits));
        if (!check(row)) return 1;
    }
    for (unsigned i = 0; i < 128; ++i) {
        row[i] = static_cast<float>(i + 1);
        row[i + 128] = -row[i];
    }
    if (!check(row)) return 1;
    for (unsigned i = 0; i < 256; ++i) row[i] = std::bit_cast<float>(0x7fc00000U + i);
    if (!check(row)) return 1;
    std::mt19937 rng(256);
    for (unsigned n = 0; n < 10000; ++n) {
        for (float& x : row) {
            const auto bits = static_cast<std::uint32_t>(rng());
            x = std::bit_cast<float>(n % 2 ? bits : bits & 0xfeffffffU);
        }
        if (!check(row)) return 1;
    }
    std::puts("PASS: 10270 bitwise comparisons, 12 exchanges per wave");
}
