#pragma once

#include "strix/core/screened_argmax_reduce.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_IU4_SCREEN_HD __host__ __device__
#else
#define STRIX_IU4_SCREEN_HD
#endif

namespace strix::core::iu4_screen {

inline constexpr std::size_t group = 64;
inline constexpr float infinity = std::numeric_limits<float>::infinity();

STRIX_IU4_SCREEN_HD inline double group_bound(const float* x) {
    double sum = 0;
    for (std::size_t i = 0; i < group; ++i)
        sum += 8.0 * ::fabs(static_cast<double>(x[i]));
    return sum;
}

// Host screen for the FP32 activation route only. Each signed nibble has
// magnitude <= 8. Bound the unscaled dot too: even a zero scale cannot
// rescue an overflowing 32-element partial. No packed codes are needed.
inline std::vector<double> group_bounds(std::span<const float> x) {
    if (x.empty() || x.size() % group)
        throw std::invalid_argument("IU4 requires complete G64 groups");
    std::vector<double> sums(x.size() / group);
    for (std::size_t i = 0; i < sums.size(); ++i)
        sums[i] = group_bound(x.data() + i * group);
    return sums;
}

// For K <= 65536, at most 4K FP32 roundings (products, adds, scales,
// reduction). 8K*u dominates gamma(4K), including FP64 summation error.
// Allow FTZ of inputs and intermediates: charge 8 * max_half * min_normal
// per operation, doubled for subsequent rounding. Keep 2x overflow headroom.
inline constexpr double limit = std::numeric_limits<float>::max() / 2.0;
inline constexpr double min_normal = std::numeric_limits<float>::min();

STRIX_IU4_SCREEN_HD inline LogitBounds row_bounds(const double* sums, std::size_t groups,
                                                 const std::uint16_t* scales) {
    constexpr LogitBounds invalid{-infinity, infinity};
    if (!groups || groups > 1024) return invalid;
    double magnitude = 0;
    for (std::size_t i = 0; i < groups; ++i) {
        if (!(sums[i] >= 0 && sums[i] <= limit)) return invalid;
        const float scale = numeric::f16_bits::f16_bits_to_f32(scales[i]);
        magnitude += sums[i] * ::fabsf(scale);
    }
    if (!(magnitude <= limit)) return invalid;
    const double operations = static_cast<double>(4 * group * groups);
    const double bound = magnitude * (1 + operations * screen_detail::eps)
                       + operations * 16 * 65504 * min_normal;
    const float upper = ::nextafterf(static_cast<float>(bound), infinity);
    return {-upper, upper};
}

inline LogitBounds row_bounds(std::span<const double> sums,
                              std::span<const std::uint16_t> scales) {
    if (scales.size() != sums.size()) return {-infinity, infinity};
    return row_bounds(sums.data(), sums.size(), scales.data());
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

#undef STRIX_IU4_SCREEN_HD
