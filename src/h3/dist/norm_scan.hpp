#pragma once
// Lossless fixed point for the admission scan's ordered FP64 sum.
#include "h3/gemm/ref.hpp"

#include <bit>
#include <cstdint>

namespace strix::h3::dist::norm_scan {

constexpr unsigned span = 15U;
constexpr std::uint64_t retry = 1ULL << 63U;
constexpr std::uint64_t sum_mask = (1ULL << 53U) - 1U;
static_assert((128ULL * 255U * 255U << (2U * span)) <= sum_mask);

#if defined(__HIPCC__) || defined(__CUDACC__)
#define H3_NORM_HD __host__ __device__
#else
#define H3_NORM_HD
#endif

// For |x| = sig * 2^(e - 134), all nonzero terms must be integral
// multiples of the unit 2^(base - 134). Every intermediate positive
// sum of squares is then exact in binary64, in any evaluation order.
H3_NORM_HD inline unsigned base_exponent(unsigned largest) {
    const unsigned e = largest >> 7;
    return e > span ? e - span : 1U;
}

H3_NORM_HD inline unsigned units(unsigned magnitude, unsigned base, bool& wide) {
    const auto v = gemm::bf16_parts(static_cast<std::uint16_t>(magnitude));
    const auto e = static_cast<unsigned>(v.ee);
    wide |= magnitude && (e < base || e == 255U);
    // The mask keeps the shift defined for zero and rejected terms.
    return static_cast<unsigned>(v.sig) << ((e - base) & 31U);
}

H3_NORM_HD inline std::uint64_t encode(std::uint64_t sum, unsigned base) {
    return sum | (std::uint64_t{base} << 53U);
}

H3_NORM_HD inline double restore(std::uint64_t encoded) {
    const auto exponent = 2U * (encoded >> 53U) + (1023U - 2U * 134U);
    const double scale = std::bit_cast<double>(exponent << 52U);
    return static_cast<double>(encoded & sum_mask) * scale;
}

#undef H3_NORM_HD

}  // namespace strix::h3::dist::norm_scan
