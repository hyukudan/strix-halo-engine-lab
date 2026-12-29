#pragma once

// Scalar coordinates for the independent threads in moe_core/half_sum.hpp.
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(threads)
#if defined(_MSC_VER)
#define __restrict__ __restrict
#endif
struct dim3 {
    unsigned x, y, z;
};
inline dim3 blockIdx{}, threadIdx{};
