#pragma once

#include "strix/core/iu4_screen_bound.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_IU4_DEVICE_HD __host__ __device__
#else
#define STRIX_IU4_DEVICE_HD
#endif

namespace strix::core::iu4_screen::device {

// C=1 FP32 AR. One caller owns the scan and both scratch planes (K/64
// doubles and rows intervals). For parallel preparation, group_bound and
// row_bounds are independently callable per group and per row. No barriers.
// exact(local_row) supplies the repeatable incumbent score, including its
// reduction order. capacity limits candidates, never the scratch extent.
// Malformed descriptors return no winner without reading either plane.
template<class Exact>
[[nodiscard]] STRIX_IU4_DEVICE_HD ScreenedArgmax top1(
    const float* x, std::size_t k, const std::uint16_t* scales, std::size_t rows,
    std::size_t seed, std::size_t capacity, double* sums, LogitBounds* bounds,
    Exact exact, std::uint32_t offset = 0) {
    const auto groups = k / group;
    if (!x || !scales || !sums || !bounds || !groups || k % group || seed >= rows ||
        rows - 1 > UINT32_MAX - offset || rows > SIZE_MAX / groups)
        return {{}, ScreenFallback::invalid_bounds};

    for (std::size_t g = 0; g < groups; ++g)
        sums[g] = group_bound(x + g * group);
    for (std::size_t r = 0; r < rows; ++r)
        bounds[r] = row_bounds(sums, groups, scales + r * groups);

    const float score = exact(seed);
    const auto b = bounds[seed];
    if (screen_detail::finite(b.upper) && score >= b.lower && score <= b.upper)
        bounds[seed] = {score, score};
    else
        bounds[seed] = {-infinity, infinity};
    auto cached = [&](std::size_t r) { return r == seed ? score : exact(r); };
    return screen_detail::reduce(bounds, rows, offset, capacity, cached);
}

} // namespace strix::core::iu4_screen::device

#undef STRIX_IU4_DEVICE_HD
