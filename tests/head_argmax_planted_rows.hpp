#pragma once
// Planted top-2 rows shared by the host contract (tests/head_argmax_tests.cpp) and the HIP device
// fixture (tests/hip_generation_output_tests.hip). Each row targets one edge of the top-2 order:
// ties, +0 / -0, subnormals (denorm_min and its negative), +/-inf and NaN rejection, a single
// token, and ties straddling the 256-logit partial boundary of the device kernels.
#include <cstdint>
#include <limits>
#include <vector>

namespace strix::head_argmax_test {

inline std::vector<std::vector<float>> planted_top2_rows() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float sub = std::numeric_limits<float>::min() / 2.0F;  // a subnormal above denorm_min
    std::vector<std::vector<float>> rows = {
        {4.0F},                                   // single token: no runner-up
        {-0.0F},                                  // single token, negative zero
        {-3.0F, 2.0F, 7.0F, -1.0F},
        {-1.0F, 5.0F, 5.0F, 5.0F},                // three-way tie at the max
        {-0.0F, 0.0F, -2.0F},                     // -0 before +0: equal, index order
        {0.0F, -0.0F, -2.0F},                     // +0 before -0
        {0.0F, tiny, -0.0F},                      // denorm_min beats both zeros
        {-tiny, -0.0F, -tiny},                    // zero beats -denorm_min
        {tiny, sub, -sub, tiny},                  // ordered subnormals, tied denorm_min runner-up
        {-sub, -tiny, -sub},                      // all-negative subnormals
        {nan, 1.0F, 2.0F},                        // non-finite rows are rejected
        {1.0F, inf, 2.0F},
        {1.0F, 2.0F, -inf},
        {nan, inf, -inf},
        {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), std::numeric_limits<float>::max()},
    };
    std::vector<float> wide(200058U, -1.0F);  // ties across partials 0/1 and the last partial
    wide[255] = wide[256] = wide.back() = 0.5F;
    rows.push_back(wide);
    std::vector<float> straddle(513U, -tiny);  // subnormal runner-up on a partial boundary
    straddle[256] = tiny;
    straddle[512] = sub;
    rows.push_back(straddle);
    wide.back() = nan;  // a NaN outside the winning partial still rejects the row
    rows.push_back(wide);
    return rows;
}

}  // namespace strix::head_argmax_test
