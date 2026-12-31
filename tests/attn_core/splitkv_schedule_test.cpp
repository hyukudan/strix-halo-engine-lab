#include "strix/attn/splitkv_merge.hpp"
#include "strix/attn/splitkv_schedule.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

using strix::attn::decode_splits;
static_assert(decode_splits(1) == 4 && decode_splits(183) == 4 && decode_splits(256) == 4);
static_assert(decode_splits(257) == 8 && decode_splits(512) == 8);
static_assert(decode_splits(513) == 16 && decode_splits(1024) == 16 && decode_splits(1025) == 32);
static_assert(strix::attn::append_threads(0) == 64 && strix::attn::append_threads(128) == 96);

namespace {
struct Partial {
    float m = -std::numeric_limits<float>::infinity();
    float l = 0, o = 0;
};

void check(unsigned n, unsigned splits) {
    std::array<Partial, 32> parts{};
    const unsigned chunk = (n + splits - 1) / splits;
    double numerator = 0, denominator = 0;
    for (unsigned i = 0; i < n; ++i) {
        const float score = 1000.0f - float((i * 37U + 17U) % 101U) / 4.0f;
        const float value = float(i % 23U) / 11.0f - 1.0f;
        const double weight = std::exp(double(score) - 1000.0);
        numerator += weight * value;
        denominator += weight;

        auto& p = parts[i / chunk];
        const float next = std::max(p.m, score);
        const float a = std::exp(p.m - next), b = std::exp(score - next);
        p.o = p.o * a + b * value;
        p.l = p.l * a + b;
        p.m = next;
    }
    float gm = parts[0].m, gl = 0, go = 0;
    for (unsigned s = 0; s < splits; ++s) gm = std::max(gm, parts[s].m);
    for (unsigned s = 0; s < splits; ++s) {
        const auto& p = parts[s];
        if (p.l == 0) continue;
        const float scale = std::exp(p.m - gm);
        gl += p.l * scale;
        go = std::fma(p.o, scale, go);
    }
    if (!(std::abs(go / gl - numerator / denominator) < 2e-6)) std::abort();
}

void check_merge(unsigned n, unsigned splits) {
    constexpr unsigned dim = 256;
    constexpr float poison = std::numeric_limits<float>::quiet_NaN();
    std::array<float, 32> maxima, mass{}, coeff;
    std::array<float, 32 * dim> partial_o;
    maxima.fill(-std::numeric_limits<float>::infinity());
    coeff.fill(poison);
    partial_o.fill(poison);

    const unsigned chunk = (n + splits - 1U) / splits;
    for (unsigned s = 0; s < splits && s * chunk < n; ++s) {
        maxima[s] = float((s * 13U) % 17U) * 0.25f;
        mass[s] = float(std::min(chunk, n - s * chunk));
        for (unsigned col = 0; col < dim; ++col)
            partial_o[s * dim + col] = float((s * 29U + col * 7U) % 101U) - 50.0f;
    }
    const float gm = *std::max_element(maxima.begin(), maxima.begin() + splits);
    for (unsigned s = 0; s < splits; ++s)
        if (mass[s] > 0.0f) coeff[s] = std::exp(maxima[s] - gm);

    for (unsigned col = 0; col < dim; ++col) {
        // Original per-column merge, recomputing each live coefficient.
        float gl = 0.0f, go = 0.0f;
        for (unsigned s = 0; s < splits; ++s) {
            if (mass[s] == 0.0f) continue;
            const float sc = std::exp(maxima[s] - gm);
            gl += mass[s] * sc;
            go = std::fma(partial_o[s * dim + col], sc, go);
        }
        const float actual = strix::attn::merge_splitkv_column<dim>(
            mass.data(), coeff.data(), partial_o.data() + col, splits);
        if (!std::isfinite(actual) || std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(go / gl))
            std::abort();
    }
}
}  // namespace

int main() {
    for (unsigned n : {1U, 31U, 33U})
        for (unsigned splits : {4U, 8U, 16U, 32U}) check_merge(n, splits);
    static_assert(decode_splits(16384U) == 32U);
    check(16384U, decode_splits(16384U));
    for (unsigned n : {1U, 7U, 183U, 256U, 257U, 512U, 513U, 1024U, 1025U, 4095U})
        for (unsigned splits : {4U, 8U, 16U, 32U}) check(n, splits);
}
