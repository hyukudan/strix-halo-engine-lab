#pragma once

// What every H64 pair format shares (rot-lut325-h64-pair-v1, rot-lut275-h64-pair-v1): the signed H64 rotation of a
// group of 64 coefficients, the tile geometry (32 lanes of one group per 64-byte-aligned tile, a 16-bit field per
// lane holding the binary16 group scale and four tag bits), the shape rules, the scale grid and the staged integer
// input. A format adds its pair codebook and the code bytes of a lane (strix/core/rot_lut325.hpp,
// strix/core/rot_lut275.hpp); the bodies both instantiate are in src/core/rot_lut_pair_body.hpp.
// Home: shared (backend-neutral format and host reference).
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_RPAIR_HD __host__ __device__
#else
#define STRIX_RPAIR_HD
#endif

namespace strix::core::rot_lut_pair {

inline constexpr unsigned kGroup = 64, kLanes = 32, kMaxInputs = 16;
inline constexpr unsigned kPairs = kGroup / 2;  // pairs of one group
inline constexpr unsigned kTileWeights = kGroup * kLanes;
inline constexpr unsigned kAlignment = 64;
inline constexpr float kUnit = 1.0F / 64.0F;  // levels are in units of 1/64 of the group scale
inline constexpr float kCodeMax = 127.0F;     // staged integer input

// The three dimensions describe a contiguous [experts, rows, columns] bank of tiles of TileBytes bytes.
// Dense matrices have one expert. No padded tails are implicit in the size.
template <unsigned TileBytes>
struct Shape {
    std::uint32_t rows{}, columns{}, experts{1};
    constexpr bool operator==(const Shape&) const = default;
    [[nodiscard]] STRIX_RPAIR_HD constexpr unsigned groups() const { return columns / kGroup; }
    // A wave spans L adjacent groups of each of 32/L rows. L divides G.
    [[nodiscard]] STRIX_RPAIR_HD constexpr unsigned lanes() const {
        const unsigned l = groups() & (0U - groups());
        return l < kLanes ? l : kLanes;
    }
    [[nodiscard]] STRIX_RPAIR_HD constexpr std::uint64_t tiles_per_expert() const {
        return static_cast<std::uint64_t>(rows) * groups() / kLanes;
    }
    // Zero for an empty, unaligned or overflowing shape. All element counts
    // and byte counts used by the host and device must fit size_t.
    [[nodiscard]] constexpr std::size_t weights() const {
        if (!rows || !columns || !experts || columns % kGroup || rows % (kLanes / lanes())) return 0;
        const auto matrix = static_cast<std::uint64_t>(rows) * columns;
        if (matrix > SIZE_MAX / experts) return 0;
        return static_cast<std::size_t>(matrix * experts);
    }
    [[nodiscard]] constexpr std::size_t bytes() const { return weights() / kTileWeights * TileBytes; }
};

// The sign diagonal is the quadratic Boolean function ab xor cd xor ef
// on the six column bits. Both a constant and a single spike spread evenly.
STRIX_RPAIR_HD constexpr bool negative(unsigned i) {
    const unsigned p = i & (i >> 1U);
    return ((p ^ (p >> 2U) ^ (p >> 4U)) & 1U) != 0;
}
// The binary16 scale bits of a lane field (bit 0..3: tag, bit 4..15: scale >> 3).
STRIX_RPAIR_HD constexpr unsigned half_bits(unsigned field) { return (field >> 1U) & 0x7ff8U; }

void fwht64(std::span<float, kGroup> x);
void rotate(std::span<float, kGroup> x);
void inverse(std::span<float, kGroup> x);
// The rotation of a group of second moments in FP64 (H' = R H R^T is rotate64 on every row, then on every column).
void rotate64(std::span<double, kGroup> x);

// Round to the closest nonnegative binary16 with three zero mantissa bits. False when the target is above the
// largest such value or is not a number.
[[nodiscard]] bool encode_scale(double target, std::uint16_t& bits);

// One group as its 32 pair codes in group order and its scale bits. Pair p = 4 * strip + j of strip 0..7 holds the
// coefficients 8 * strip + j (first coordinate) and 8 * strip + j + 4 (second). The meaning of a code is the format's.
struct Pairs {
    std::array<std::uint8_t, kPairs> code{};
    std::uint16_t scale{};  // positive finite binary16, low three bits zero; 0 with all-zero codes for a zero group
};

// Integer evaluation input, shared by every pair format. A rotated input group is coded as 64 signed bytes with one
// FP32 step:
//   peak = max |x| of the group (any nonfinite value makes the step NaN),
//   step = peak / 127, code = rint(clamp(x * (127 / peak), -127, 127)).
// x [R,K] in the source basis. codes [R,K], steps [R,K/64].
void stage_a8(std::span<const float> x, unsigned columns, std::span<std::int8_t> codes, std::span<float> steps);

}  // namespace strix::core::rot_lut_pair

#undef STRIX_RPAIR_HD
