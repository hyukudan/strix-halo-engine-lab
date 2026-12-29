#pragma once

#include "strix/core/screened_argmax_reduce.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <vector>

namespace strix::core::iu4_screen {

inline constexpr std::size_t group = 64;
inline constexpr float infinity = std::numeric_limits<float>::infinity();

// Host screen for the FP32 activation route only. Each signed nibble has
// magnitude <= 8. Bound the unscaled dot too: even a zero scale cannot
// rescue an overflowing 32-element partial. No packed codes are needed.
inline std::vector<double> group_bounds(std::span<const float> x) {
    if (x.empty() || x.size() % group)
        throw std::invalid_argument("IU4 requires complete G64 groups");
    std::vector<double> sums(x.size() / group);
    for (std::size_t i = 0; i < x.size(); ++i)
        sums[i / group] += 8.0 * std::abs(static_cast<double>(x[i]));
    return sums;
}

// For K <= 65536, at most 4K FP32 roundings (products, adds, scales,
// reduction). 8K*u dominates gamma(4K), including FP64 summation error.
// Allow FTZ of inputs and intermediates: charge 8 * max_half * min_normal
// per operation, doubled for subsequent rounding. Keep 2x overflow headroom.
inline LogitBounds row_bounds(std::span<const double> sums,
                              std::span<const std::uint16_t> scales) {
    constexpr LogitBounds invalid{-infinity, infinity};
    constexpr double limit = std::numeric_limits<float>::max() / 2.0;
    if (sums.empty() || sums.size() > 1024 || scales.size() != sums.size()) return invalid;
    double magnitude = 0;
    for (std::size_t i = 0; i < sums.size(); ++i) {
        if (!(sums[i] >= 0 && sums[i] <= limit)) return invalid;
        const float scale = numeric::f16_bits::f16_bits_to_f32(scales[i]);
        magnitude += sums[i] * std::abs(scale);
    }
    if (!(magnitude <= limit)) return invalid;
    const double operations = static_cast<double>(4 * group * sums.size());
    const double bound = magnitude * (1 + operations * std::numeric_limits<float>::epsilon())
                       + operations * 16 * 65504 * std::numeric_limits<float>::min();
    const float upper = std::nextafter(static_cast<float>(bound), infinity);
    return {-upper, upper};
}

// Row-major SOA scale tail, one binary16 per group. Supply the incumbent
// scorer unchanged (including its reduction order). A predicted local seed
// establishes an exact floor. Cache it even during a full fallback.
template<class Exact>
ScreenedArgmax top1(std::span<const float> x, std::span<const std::uint16_t> scales,
                    std::size_t seed, std::size_t capacity, Exact exact,
                    std::uint32_t offset = 0) {
    const auto sums = group_bounds(x);
    const auto rows = scales.size() / sums.size();
    if (scales.size() % sums.size() || seed >= rows)
        throw std::invalid_argument("invalid IU4 scale plane or seed");
    const float score = exact(seed);
    std::vector<LogitBounds> bounds(rows);
    for (std::size_t r = 0; r < rows; ++r)
        bounds[r] = row_bounds(sums, scales.subspan(r * sums.size(), sums.size()));
    if (score >= bounds[seed].lower && score <= bounds[seed].upper && std::isfinite(bounds[seed].upper))
        bounds[seed] = {score, score};
    else
        bounds[seed] = {-infinity, infinity};
    return screened_argmax_reduce(bounds, offset, capacity,
                                  [&](std::size_t r) { return r == seed ? score : exact(r); });
}

} // namespace strix::core::iu4_screen
