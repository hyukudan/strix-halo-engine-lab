#pragma once
#include "strix/weight/formats/scalar_float.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PACKED_HD __host__ __device__
#else
#define STRIX_PACKED_HD
#endif

namespace strix::weight {
STRIX_PACKED_HD inline unsigned nibble(unsigned packed, unsigned column) {
    return (packed >> (4U * (column & 1U))) & 15U;
}

// The fractional offset is added in FP32 before scaling and rounding to BF16.
STRIX_PACKED_HD inline float fractional_q4(unsigned code, float offset, float scale) {
    return scalar_float::bf16_round((static_cast<float>(code) + offset) * scale);
}

STRIX_PACKED_HD inline float nvfp4_weight(unsigned code, std::uint8_t block, float multiplier) {
    return scalar_float::e2m1(static_cast<std::uint8_t>(code)) * scalar_float::e4m3(block) * multiplier;
}
} // namespace strix::weight
#undef STRIX_PACKED_HD
