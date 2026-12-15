#pragma once

// rot-lut225-h64-pair-v1. The 2.25-bit member of the H64 pair formats (strix/core/rot_lut_pair.hpp): the rotation,
// tile geometry (32 lanes of one 64-coefficient group per 64-byte-aligned tile), group scale and lane field of
// rot-lut325-h64-pair-v1, with four bits per pair (one nibble per pair, no mask plane). One tile is 576 bytes for
// 2048 weights (9 x 64 B):
//   [0, 512)    per lane 16 bytes: the 32 pair nibbles of the group, pair 4 * strip + j in byte 4 * (strip / 2) + j,
//               low nibble for an even strip and high nibble for an odd one
//   [512, 576)  per lane 2 bytes: the field (binary16 group scale and four tag bits), as rot-lut325
// All multibyte fields are little endian. There is no prefix, padding, row scale or out-of-band table.
// See docs/engine/rot-lut325.md ("rot-lut225").
#include "strix/core/rot_lut_pair.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_R225_HD __host__ __device__
#else
#define STRIX_R225_HD
#endif
// The codebook trait below is device-visible for HIP (the HIP pair coder). CUDA translation units read it on the host
// only, as rot_lut325::PairCodebook.
#if defined(__HIPCC__)
#define STRIX_R225_CODER_HD __host__ __device__
#else
#define STRIX_R225_CODER_HD
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define STRIX_R225_CODER_UNROLL _Pragma("unroll")
#else
#define STRIX_R225_CODER_UNROLL
#endif

namespace strix::core::rot_lut225 {

inline constexpr std::string_view kIdentity = "rot-lut225-h64-pair-v1";
using rot_lut_pair::kAlignment, rot_lut_pair::kCodeMax, rot_lut_pair::kGroup, rot_lut_pair::kLanes;
using rot_lut_pair::kMaxInputs, rot_lut_pair::kTileWeights, rot_lut_pair::kUnit;
using rot_lut_pair::fwht64, rot_lut_pair::half_bits, rot_lut_pair::inverse, rot_lut_pair::negative;
using rot_lut_pair::rotate, rot_lut_pair::stage_a8;
using rot_lut_pair::Pairs;
inline constexpr unsigned kNibbleBytes = 16, kCodes = kNibbleBytes;
inline constexpr unsigned kScaleOffset = kLanes * kCodes;
inline constexpr unsigned kTileBytes = kScaleOffset + 2 * kLanes;
inline constexpr unsigned kMagic = 0x01323252U;  // R22, revision 1
inline constexpr double kBitsPerWeight = 8.0 * kTileBytes / kTileWeights;
struct alignas(kAlignment) Tile {
    std::uint8_t bytes[kTileBytes];
};
static_assert(sizeof(Tile) == 576 && alignof(Tile) == kAlignment && kBitsPerWeight == 2.25);

// A contiguous [experts, rows, columns] bank; dense matrices have one expert.
using Shape = rot_lut_pair::Shape<kTileBytes>;

// A pair is one of 16 points: four per quadrant, mirrored independently by the two signs. One nibble n in [0..15]
// encodes (sign_x = n >> 3, sign_y = (n >> 2) & 1, mag_pair = n & 3): the first coordinate reads kX[((n >> 1) & 4) | (n & 3)]
// and the second reads kY[n & 7]. Because each coordinate has 8 signed entries, device decode is a single 8-byte permute
// (prmt.b32 / v_perm_b32) with no mask plane or XOR. Levels are in units of 1/64 of the group scale. The four magnitude
// points were fitted (Lloyd, least-squares group scale, one diagonal point for exact flat/spike representation) to
// H64-rotated groups of MXFP4 expert weights and of Gaussian rows.
inline constexpr std::array<std::int8_t, 8> kX{26, 30, 59, 102, -26, -30, -59, -102};
inline constexpr std::array<std::int8_t, 8> kY{26, 72, 127, 39, -26, -72, -127, -39};

// Levels the plain search starts from: the usage-weighted RMS coordinate of the four points, the top level, and the
// diagonal point a flat magnitude vector lands on.
inline constexpr double kRmsLevel = 62.5, kTopLevel = 127.0, kFlatLevel = 26.0;

// A pair code is one nibble n = (sign_x << 3) | (sign_y << 2) | (mag_pair & 3).
inline constexpr unsigned kPairCodes = 16;
constexpr int level_x(unsigned code) { return kX[((code >> 1U) & 4U) | (code & 3U)]; }
constexpr int level_y(unsigned code) { return kY[code & 7U]; }

// Four pairs of one strip as their four 3-bit selectors (one per byte, in 0..7) for the first and second coordinates:
// low nibbles of a plane word for the even strip (odd = 0), high nibbles for the odd strip (odd = 1).
STRIX_R225_HD constexpr std::uint32_t strip_nibbles(std::uint32_t word, unsigned odd) {
    return (word >> (4U * odd)) & 0x0f0f0f0fU;
}
STRIX_R225_HD constexpr std::uint32_t strip_first(std::uint32_t word, unsigned odd) {
    const std::uint32_t shifted = word >> (4U * odd);
    return ((shifted >> 1U) & 0x04040404U) | (shifted & 0x03030303U);
}
STRIX_R225_HD constexpr std::uint32_t strip_second(std::uint32_t word, unsigned odd) {
    return (word >> (4U * odd)) & 0x07070707U;
}

// One group. words[i], i < 4, hold strips 2 i (low nibbles) and 2 i + 1 (high nibbles). No mask plane.
struct Group {
    std::array<std::uint32_t, 4> words{};
    std::uint16_t scale{};  // positive finite binary16, low three bits zero
};
// The 2.25-bit codebook and lane bytes as host and device coders read them (strix/core/rot_lut_pair_fit.hpp).
struct PairCodebook {
    using Group = rot_lut225::Group;
    static constexpr unsigned kTileBytes = rot_lut225::kTileBytes, kMagic = rot_lut225::kMagic;
    using Shape = rot_lut_pair::Shape<kTileBytes>;
    static constexpr unsigned kScaleOffset = rot_lut225::kScaleOffset;
    static constexpr const char* kName = "rot-lut225";
    // Start scales: the usage-weighted RMS level of the codebook, its top level, the diagonal point of a flat
    // magnitude vector, and a wider grid for the tails.
    static constexpr double kSeedRms = 64.0 / kRmsLevel, kSeedPeak = 64.0 / kTopLevel, kSeedFlat = 64.0 / kFlatLevel,
                            kSeedTail = 64.0 / (0.8 * kRmsLevel);

    STRIX_R225_CODER_HD static constexpr int level_x(unsigned code) { return rot_lut225::level_x(code); }
    STRIX_R225_CODER_HD static constexpr int level_y(unsigned code) { return rot_lut225::level_y(code); }
    STRIX_R225_CODER_HD static constexpr unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return (code & 3U) | (x_negative ? 8U : 0U) | (y_negative ? 4U : 0U);
    }
    // The four magnitude points, the lowest index on ties.
    STRIX_R225_CODER_HD static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0;
        double distance = std::numeric_limits<double>::infinity();
        STRIX_R225_CODER_UNROLL
        for (unsigned c = 0; c < 4U; ++c) {
            const double dx = a - scale * kX[c], dy = b - scale * kY[c];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
    STRIX_R225_CODER_HD static Group encode(const Pairs& pairs) {
        Group group{};
        if (!pairs.scale) return group;
        group.scale = pairs.scale;
        STRIX_R225_CODER_UNROLL
        for (unsigned strip = 0; strip < 8U; ++strip)
            STRIX_R225_CODER_UNROLL
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned code = pairs.code[4U * strip + j] & 15U;
                group.words[strip / 2U] |= code << (8U * j + 4U * (strip & 1U));
            }
        return group;
    }
    // The code bytes of one lane (its scale field is the tile's, written by the caller).
    STRIX_R225_CODER_HD static void store(std::uint8_t* tile, unsigned lane, const Group& group) {
        STRIX_R225_CODER_UNROLL
        for (unsigned w = 0; w < 4U; ++w)
            STRIX_R225_CODER_UNROLL
            for (unsigned b = 0; b < 4U; ++b)
                tile[kNibbleBytes * lane + 4U * w + b] = static_cast<std::uint8_t>(group.words[w] >> (8U * b));
    }
};

[[nodiscard]] Group quantize(std::span<const float, kGroup> source);
// The same search on a group that is already rotated (the calibrated coder's start point).
[[nodiscard]] Group quantize_rotated(std::span<const float, kGroup> rotated);
// A group from and to its pair codes in group order. encode of a zero scale is the canonical zero group.
[[nodiscard]] Group encode(const Pairs& pairs);
[[nodiscard]] Pairs decode(const Group& group);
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
// The image of groups chosen by any coder, in [expert, row, group] order (shape.weights() / 64 of them).
[[nodiscard]] Image pack_groups(Shape shape, std::span<const Group> groups);

// The device reference uses the same FP32 endpoints as the wave:
// signed H64 on x, ascending FMAs within each lane, XOR tree across L.
// Inputs [R,K], output [R,N]. Pass one expert index for an uncombined bank.
void gemv(View matrix, std::span<const float> x, unsigned inputs, std::span<float> out, unsigned expert = 0);

// Integer evaluation, its own arithmetic identity over the same image: the staged input of
// rot_lut_pair::stage_a8, fma(float(sum level * code), weight scale * step, lane sum) per group, lanes and XOR tree
// of gemv. Every output depends on its own input row and expert only.
inline constexpr std::string_view kIntegerIdentity = "rot-lut225-h64-pair-a8g64-v1";
// The 64 signed levels of one group in ascending local column order.
void levels(const Group& group, std::span<std::int8_t, kGroup> out);
// Staged inputs [R,K] and [R,K/64], output [R,N]. R is not limited here.
void gemv_a8(View matrix, std::span<const std::int8_t> codes, std::span<const float> steps, unsigned inputs,
             std::span<float> out, unsigned expert = 0);

// Rows [first_row, +rows) and groups [first_group, +groups) of one expert as the tiles of one expert of a bank of
// shape `bank` (bank.rows == rows, bank.columns == 64 * groups). Codes and scales are copied unchanged.
[[nodiscard]] bool window_fits(Shape source, unsigned expert, unsigned first_row, unsigned rows,
                               unsigned first_group, unsigned groups) noexcept;
void window(View matrix, unsigned expert, unsigned first_row, unsigned rows, unsigned first_group,
            unsigned groups, Shape bank, std::span<std::uint8_t> out);

}  // namespace strix::core::rot_lut225

#undef STRIX_R225_HD
#undef STRIX_R225_CODER_HD
#undef STRIX_R225_CODER_UNROLL
