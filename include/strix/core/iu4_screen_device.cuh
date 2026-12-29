#pragma once

#include "strix/core/iu4_screen_bound.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_IU4_DEVICE_HD __host__ __device__
#else
#define STRIX_IU4_DEVICE_HD
#endif

namespace strix::core::iu4_screen::device {

// A half2 scorer rounds each activation and performs 16 half FMAs per
// component. 1.02 exceeds (1 - 2^-11)^-17. Charge a full half normal
// for each conversion (amplified by 8) and FMA, including possible FTZ.
// Reject groups without ample headroom for every half partial.
STRIX_IU4_DEVICE_HD inline double activation_bound(const float* x, bool half2) {
    const double sum = group_bound(x);
    if (!half2) return sum;
    const double padded = (sum + group * 9.0 / 16384.0) * 1.02;
    return padded <= 32752.0 ? padded : -1.0;
}

// mask[0] counts survivors, mask[1] requests exhaustive scoring.
// Keep row indices intact for the incumbent warp and tie reduction.
STRIX_IU4_DEVICE_HD inline bool score_row(const unsigned* mask, unsigned row, unsigned capacity) {
    return mask[1] || mask[0] > capacity || mask[2 + row];
}

STRIX_IU4_DEVICE_HD inline bool survives(float upper, float floor) {
    return upper >= static_cast<double>(floor) - screen_detail::tie_margin(floor);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
static __global__ void prepare(const float* x, unsigned groups, bool half2,
                               double* sums, unsigned* mask) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (!g) mask[0] = mask[1] = 0;
    if (g < groups) sums[g] = activation_bound(x + g * group, half2);
}

// The preceding exact sample supplies a lower bound on the maximum.
// The next launch sees the complete count even during graph replay.
static __global__ void screen(const double* sums, unsigned groups, const std::uint16_t* scales,
                              unsigned rows, const float* sample, unsigned* mask) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float upper = row_bounds(sums, groups, scales + std::size_t(r) * groups).upper;
    if (!screen_detail::finite(upper) || !screen_detail::finite(*sample))
        atomicExch(mask + 1, 1U);
    const bool keep = survives(upper, *sample);
    mask[2 + r] = keep;
    if (keep) atomicAdd(mask, 1U);
}
#endif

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
