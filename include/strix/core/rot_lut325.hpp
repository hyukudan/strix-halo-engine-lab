#pragma once

// rot-lut325-h64-pair-v1. One 64-byte-aligned tile is 32 groups of 64
// coefficients. All multibyte fields are little endian. There is no prefix,
// padding, row scale or out-of-band table. See docs/engine/rot-lut325.md.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_R325_HD __host__ __device__
#else
#define STRIX_R325_HD
#endif

namespace strix::core::rot_lut325 {

inline constexpr std::string_view kIdentity = "rot-lut325-h64-pair-v1";
inline constexpr unsigned kGroup = 64, kLanes = 32, kMaxInputs = 16;
inline constexpr unsigned kCodes = 24, kScaleOffset = kLanes * kCodes;
inline constexpr unsigned kTileBytes = kScaleOffset + 2 * kLanes;
inline constexpr unsigned kTileWeights = kGroup * kLanes;
inline constexpr unsigned kAlignment = 64;
inline constexpr unsigned kMagic = 0x01353252U;  // R25, revision 1
inline constexpr double kBitsPerWeight = 8.0 * kTileBytes / kTileWeights;
struct alignas(kAlignment) Tile {
    std::uint8_t bytes[kTileBytes];
};
static_assert(sizeof(Tile) == 832 && alignof(Tile) == kAlignment && kBitsPerWeight == 3.25);

// The three dimensions describe a contiguous [experts, rows, columns] bank.
// Dense matrices have one expert. No padded tails are implicit in the size.
struct Shape {
    std::uint32_t rows{}, columns{}, experts{1};
    constexpr bool operator==(const Shape&) const = default;
    [[nodiscard]] STRIX_R325_HD constexpr unsigned groups() const { return columns / kGroup; }
    // A wave spans L adjacent groups of each of 32/L rows. L divides G.
    [[nodiscard]] STRIX_R325_HD constexpr unsigned lanes() const {
        const unsigned l = groups() & (0U - groups());
        return l < kLanes ? l : kLanes;
    }
    [[nodiscard]] STRIX_R325_HD constexpr std::uint64_t tiles_per_expert() const {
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
    [[nodiscard]] constexpr std::size_t bytes() const { return weights() / kTileWeights * kTileBytes; }
};

// Coordinate X is indexed by pair bits 0..3, Y by bits 2..5. Shared
// bits 2..3 select a Cartesian subgrid, the other four select magnitudes
// and signs within it. These are levels in units of 1/64.
inline constexpr std::array<std::int8_t, 16> kX{
    11, 53, -11, -53, 29, 87, -29, -87, 12, 40, -12, -40, 72, 119, -72, -119};
inline constexpr std::array<std::int8_t, 16> kY{
    34, 35, 12, 13, 89, 124, 60, 64, -34, -35, -12, -13, -89, -124, -60, -64};
inline constexpr float kUnit = 1.0F / 64.0F;

// The sign diagonal is the quadratic Boolean function ab xor cd xor ef
// on the six column bits. Both a constant and a single spike spread evenly.
STRIX_R325_HD constexpr bool negative(unsigned i) {
    const unsigned p = i & (i >> 1U);
    return ((p ^ (p >> 2U) ^ (p >> 4U)) & 1U) != 0;
}

// Four pairs in parallel. Each byte of a,b,c holds one six-bit pair and
// two bits of a fourth. The result has four six-bit selectors in byte lanes.
STRIX_R325_HD constexpr std::uint32_t fourth(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    return ((a >> 6U) & 0x03030303U) | ((b >> 4U) & 0x0c0c0c0cU) | ((c >> 2U) & 0x30303030U);
}
STRIX_R325_HD constexpr unsigned half_bits(unsigned field) { return (field >> 1U) & 0x7ff8U; }

// Independent one-group coder. words[0..2] and words[3..5] each encode
// four strips of 8 values. In strip p, pair j gives positions j and j+4.
struct Group {
    std::array<std::uint32_t, 6> words{};
    std::uint16_t scale{};  // positive finite binary16, low three bits zero
};
void fwht64(std::span<float, kGroup> x);
void rotate(std::span<float, kGroup> x);
void inverse(std::span<float, kGroup> x);
[[nodiscard]] Group quantize(std::span<const float, kGroup> source);
void unpack_rotated(const Group& group, std::span<float, kGroup> out);
void dequantize(const Group& group, std::span<float, kGroup> out);
[[nodiscard]] bool valid_tile(Shape expected, std::span<const std::uint8_t> tile);

// Borrowed checked view of immutable LE bytes. Unaligned file spans are
// supported on the host. A device upload must use a kAlignment-aligned base.
class View {
public:
    [[nodiscard]] static View open(std::span<const std::uint8_t> bytes);
    [[nodiscard]] Shape shape() const noexcept { return shape_; }
    [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept { return bytes_; }
    [[nodiscard]] Group group(unsigned expert, unsigned row, unsigned g) const;
    void unpack(std::span<float> out) const;

private:
    View(Shape s, std::span<const std::uint8_t> bytes) : shape_(s), bytes_(bytes) {}
    Shape shape_;
    std::span<const std::uint8_t> bytes_;
};

using Image = std::vector<Tile>;
[[nodiscard]] inline std::span<const std::uint8_t> bytes(std::span<const Tile> image) {
    return {reinterpret_cast<const std::uint8_t*>(image.data()), image.size_bytes()};
}
[[nodiscard]] Image pack(Shape shape, std::span<const float> source);

// The device reference uses the same FP32 endpoints as the wave:
// signed H64 on x, ascending FMAs within each lane, XOR tree across L.
// Inputs [R,K], output [R,N]. Pass one expert index for an uncombined bank.
void gemv(View matrix, std::span<const float> x, unsigned inputs, std::span<float> out, unsigned expert = 0);

// Integer evaluation, its own arithmetic identity over the same image.
// A rotated input group is coded as 64 signed bytes with one FP32 step:
//   peak = max |x| of the group (any nonfinite value makes the step NaN),
//   step = peak / 127, code = rint(clamp(x * (127 / peak), -127, 127)).
// A group contributes fma(float(sum level * code), weight scale * step,
// lane sum), where the integer sum is exact and the weight scale is the
// stored binary16 value times 1/64. Lanes and their XOR tree are those
// of gemv. Every output depends on its own input row and expert only.
inline constexpr std::string_view kIntegerIdentity = "rot-lut325-h64-pair-a8g64-v1";
inline constexpr float kCodeMax = 127.0F;
// The 64 signed levels of one group in ascending local column order.
void levels(const Group& group, std::span<std::int8_t, kGroup> out);
// x [R,K] in the source basis. codes [R,K], steps [R,K/64].
void stage_a8(std::span<const float> x, unsigned columns, std::span<std::int8_t> codes, std::span<float> steps);
// Staged inputs [R,K] and [R,K/64], output [R,N]. R is not limited here.
void gemv_a8(View matrix, std::span<const std::int8_t> codes, std::span<const float> steps, unsigned inputs,
             std::span<float> out, unsigned expert = 0);

// Rows [first_row, +rows) and groups [first_group, +groups) of one expert
// as the tiles of one expert of a bank of shape `bank` (bank.rows == rows,
// bank.columns == 64 * groups). Codes and scales are copied unchanged,
// so the values of the window are those of the source. A tensor-parallel
// rank keeps its output rows or its input columns this way, and a bank is
// assembled from one window per expert. out holds bank.bytes() / experts.
[[nodiscard]] bool window_fits(Shape source, unsigned expert, unsigned first_row, unsigned rows,
                               unsigned first_group, unsigned groups) noexcept;
void window(View matrix, unsigned expert, unsigned first_row, unsigned rows, unsigned first_group,
            unsigned groups, Shape bank, std::span<std::uint8_t> out);

}  // namespace strix::core::rot_lut325

#undef STRIX_R325_HD
