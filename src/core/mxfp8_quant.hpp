#pragma once

#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_MXFP8_HD __host__ __device__ inline
#else
#define STRIX_MXFP8_HD inline
#endif

namespace strix::core::mxfp8_quant {

inline constexpr unsigned kBlock = 32U;
inline constexpr float kMax = 448.0F;

// Smallest representable UE8M0 multiplier that contains a finite nonzero
// amax in E4M3. 448 = 1.75 * 2^8. Compare the mantissa at that exact boundary.
STRIX_MXFP8_HD std::uint8_t block_scale(float amax) {
    const auto bits = weight::scalar_float::f2u(amax);
    const auto exponent = (bits >> 23U) & 255U;
    if ((bits & 0x7FFFFFFFU) == 0U) return 127U;
    if (exponent == 255U) return 254U;
    const unsigned bias = (bits & 0x7FFFFFU) > 0x600000U ? 7U : 8U;
    return exponent > bias ? static_cast<std::uint8_t>(exponent - bias) : 0U;
}

STRIX_MXFP8_HD float normalize(float value, std::uint8_t scale) {
    return value * weight::scalar_float::e8m0(static_cast<std::uint8_t>(254U - scale));
}

STRIX_MXFP8_HD std::uint8_t encode(float value, std::uint8_t scale) {
    return weight::scalar_float::e4m3_encode(normalize(value, scale));
}

// Row layout: width E4M3 codes followed by one E8M0 scale per complete block.
STRIX_MXFP8_HD float decode(const std::uint8_t* row, std::size_t width, std::size_t col) {
    return weight::scalar_float::e4m3(row[col]) * weight::scalar_float::e8m0(row[width + col / kBlock]);
}

}  // namespace strix::core::mxfp8_quant

#undef STRIX_MXFP8_HD
