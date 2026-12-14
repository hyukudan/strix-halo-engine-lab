#include "strix/core/rot_lut_pair.hpp"

#include "core/hadamard_reference.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::core::rot_lut_pair {
namespace {

namespace half = weight::ieee_half;

void signs(std::span<float, kGroup> x) {
    for (unsigned i = 0; i < kGroup; ++i)
        if (negative(i)) x[i] = -x[i];
}

}  // namespace

void fwht64(std::span<float, kGroup> x) { hadamard_reference(x); }

void rotate(std::span<float, kGroup> x) {
    signs(x);
    fwht64(x);
}

void inverse(std::span<float, kGroup> x) {
    fwht64(x);
    signs(x);
}

void rotate64(std::span<double, kGroup> x) {
    for (unsigned i = 0; i < kGroup; ++i)
        if (negative(i)) x[i] = -x[i];
    for (unsigned stride = 1; stride < kGroup; stride *= 2)
        for (unsigned base = 0; base < kGroup; base += 2 * stride)
            for (unsigned j = 0; j < stride; ++j) {
                const double left = x[base + j], right = x[base + j + stride];
                x[base + j] = left + right;
                x[base + j + stride] = left - right;
            }
    for (auto& value : x) value *= 0.125;
}

// Compare the unrounded target to the midpoint to avoid double rounding.
bool encode_scale(double target, std::uint16_t& bits) {
    std::uint16_t h{};
    if (target > half::decode(0x7bf8U) || !half::encode_finite(static_cast<float>(target), h)) return false;
    bits = static_cast<std::uint16_t>(h & 0x7ff8U);
    if (bits != 0x7bf8U) {
        const auto next = static_cast<std::uint16_t>(bits + 8U);
        const double mid = 0.5 * (half::decode(bits) + half::decode(next));
        if (target > mid || (target == mid && (bits & 8U))) bits = next;
    }
    return true;
}

void stage_a8(std::span<const float> x, unsigned columns, std::span<std::int8_t> codes, std::span<float> steps) {
    if (!columns || columns % kGroup || x.size() % columns || codes.size() != x.size() ||
        steps.size() != x.size() / kGroup)
        throw std::invalid_argument("rot-lut pair: invalid staged input shape");
    for (std::size_t g = 0; g < steps.size(); ++g) {
        std::array<float, kGroup> v;
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(g * kGroup), kGroup, v.begin());
        rotate(v);
        float peak = 0.0F;
        for (const float f : v) peak = std::fmax(peak, std::isfinite(f) ? std::fabs(f) : std::numeric_limits<float>::infinity());
        auto* q = codes.data() + g * kGroup;
        std::fill_n(q, kGroup, std::int8_t{0});
        if (!std::isfinite(peak)) {
            steps[g] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        steps[g] = peak / kCodeMax;
        if (peak == 0.0F) continue;
        // The reciprocal of a tiny peak overflows. Keep one rule on both sides of that threshold.
        const bool reciprocal = peak >= 0x1p-119F;
        const float inv = reciprocal ? kCodeMax / peak : 0.0F;
        for (unsigned i = 0; i < kGroup; ++i) {
            const float code = reciprocal ? v[i] * inv : (v[i] / peak) * kCodeMax;
            q[i] = static_cast<std::int8_t>(std::nearbyint(std::fmin(kCodeMax, std::fmax(-kCodeMax, code))));
        }
    }
}

}  // namespace strix::core::rot_lut_pair
