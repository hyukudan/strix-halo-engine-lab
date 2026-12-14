#pragma once

// rot-lut275-h64-pair-v1. The 2.75-bit member of the H64 pair formats (strix/core/rot_lut_pair.hpp): the rotation,
// tile geometry (32 lanes of one 64-coefficient group per 64-byte-aligned tile), group scale and lane field of
// rot-lut325-h64-pair-v1, with five bits per pair instead of six. One tile is 704 bytes for 2048 weights:
//   [0, 512)    per lane 16 bytes: the 32 pair nibbles of the group, pair 4 * strip + j in byte 4 * (strip / 2) + j,
//               low nibble for an even strip and high nibble for an odd one
//   [512, 640)  per lane 4 bytes: one bit per pair, pair 4 * strip + j in bit `strip` of byte j
//   [640, 704)  per lane 2 bytes: the field (binary16 group scale and four tag bits), as rot-lut325
// All multibyte fields are little endian. There is no prefix, padding, row scale or out-of-band table.
// See docs/engine/rot-lut325.md ("rot-lut275").
#include "strix/core/rot_lut_pair.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_R275_HD __host__ __device__
#else
#define STRIX_R275_HD
#endif
// The codebook trait below is device-visible for HIP (the HIP pair coder). CUDA translation units read it on the host
// only, as rot_lut325::PairCodebook.
#if defined(__HIPCC__)
#define STRIX_R275_CODER_HD __host__ __device__
#else
#define STRIX_R275_CODER_HD
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define STRIX_R275_CODER_UNROLL _Pragma("unroll")
#else
#define STRIX_R275_CODER_UNROLL
#endif

namespace strix::core::rot_lut275 {

inline constexpr std::string_view kIdentity = "rot-lut275-h64-pair-v1";
using rot_lut_pair::kAlignment, rot_lut_pair::kCodeMax, rot_lut_pair::kGroup, rot_lut_pair::kLanes;
using rot_lut_pair::kMaxInputs, rot_lut_pair::kTileWeights, rot_lut_pair::kUnit;
using rot_lut_pair::fwht64, rot_lut_pair::half_bits, rot_lut_pair::inverse, rot_lut_pair::negative;
using rot_lut_pair::rotate, rot_lut_pair::stage_a8;
using rot_lut_pair::Pairs;
inline constexpr unsigned kNibbleBytes = 16, kMaskBytes = 4, kCodes = kNibbleBytes + kMaskBytes;
inline constexpr unsigned kMaskOffset = kLanes * kNibbleBytes, kScaleOffset = kLanes * kCodes;
inline constexpr unsigned kTileBytes = kScaleOffset + 2 * kLanes;
inline constexpr unsigned kMagic = 0x01373252U;  // R27, revision 1
inline constexpr double kBitsPerWeight = 8.0 * kTileBytes / kTileWeights;
struct alignas(kAlignment) Tile {
    std::uint8_t bytes[kTileBytes];
};
static_assert(sizeof(Tile) == 704 && alignof(Tile) == kAlignment && kBitsPerWeight == 2.75);

// A contiguous [experts, rows, columns] bank; dense matrices have one expert.
using Shape = rot_lut_pair::Shape<kTileBytes>;

// A pair is one of 32 points: eight per quadrant, mirrored by the two signs. The nibble n of a pair selects its
// first coordinate, kX[n] (bit 3: negative), and with the pair's mask bit b the second, kY[n ^ (b << 3)]: the mask
// bit says that the two signs differ. Levels are in units of 1/64 of the group scale. The eight magnitude points
// were fitted (Lloyd, least-squares group scale) to H64-rotated groups of FP4 expert weights and of Gaussian rows.
inline constexpr std::array<std::int8_t, 16> kX{
    17, 19, 21, 39, 54, 58, 106, 109, -17, -19, -21, -39, -54, -58, -106, -109};
inline constexpr std::array<std::int8_t, 16> kY{
    14, 44, 81, 127, 18, 58, 88, 24, -14, -44, -81, -127, -18, -58, -88, -24};

// Levels the plain search starts from: the RMS coordinate of the eight points, the top level, and the diagonal point
// a flat magnitude vector lands on.
inline constexpr double kRmsLevel = 66.0, kTopLevel = 127.0, kFlatLevel = 58.0;

// A pair code is nibble | mask bit << 4.
inline constexpr unsigned kPairCodes = 32;
constexpr int level_x(unsigned code) { return kX[code & 15U]; }
constexpr int level_y(unsigned code) { return kY[(code & 15U) ^ ((code >> 1U) & 8U)]; }

// Four pairs of one strip as their four nibbles, one per byte: the low nibbles of a plane word for the even strip
// of the word and the high nibbles for the odd one.
STRIX_R275_HD constexpr std::uint32_t strip_nibbles(std::uint32_t word, unsigned odd) {
    return (word >> (4U * odd)) & 0x0f0f0f0fU;
}
// The second-coordinate selectors of strip `strip` from its nibbles and the group's mask word.
STRIX_R275_HD constexpr std::uint32_t strip_second(std::uint32_t nibbles, std::uint32_t mask, unsigned strip) {
    return nibbles ^ (((mask >> strip) << 3U) & 0x08080808U);
}

// One group. words[i], i < 4, hold strips 2 i (low nibbles) and 2 i + 1 (high nibbles); mask holds the 32 mask bits.
struct Group {
    std::array<std::uint32_t, 4> words{};
    std::uint32_t mask{};
    std::uint16_t scale{};  // positive finite binary16, low three bits zero
};
// The 2.75-bit codebook and lane bytes as host and device coders read them (strix/core/rot_lut_pair_fit.hpp).
struct PairCodebook {
    using Group = rot_lut275::Group;
    static constexpr unsigned kTileBytes = rot_lut275::kTileBytes, kMagic = rot_lut275::kMagic;
    using Shape = rot_lut_pair::Shape<kTileBytes>;
    static constexpr unsigned kScaleOffset = rot_lut275::kScaleOffset;
    static constexpr const char* kName = "rot-lut275";
    // Start scales: the usage-weighted RMS level of the codebook, its top level, the diagonal point of a flat
    // magnitude vector, and a wider grid for the tails.
    static constexpr double kSeedRms = 64.0 / kRmsLevel, kSeedPeak = 64.0 / kTopLevel, kSeedFlat = 64.0 / kFlatLevel,
                            kSeedTail = 64.0 / (0.8 * kRmsLevel);

    STRIX_R275_CODER_HD static constexpr int level_x(unsigned code) { return rot_lut275::level_x(code); }
    STRIX_R275_CODER_HD static constexpr int level_y(unsigned code) { return rot_lut275::level_y(code); }
    STRIX_R275_CODER_HD static constexpr unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 8U : 0U) | (x_negative != y_negative ? 16U : 0U);
    }
    // The eight magnitude points, the lowest index on ties.
    STRIX_R275_CODER_HD static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0;
        double distance = std::numeric_limits<double>::infinity();
        STRIX_R275_CODER_UNROLL
        for (unsigned c = 0; c < 8U; ++c) {
            const double dx = a - scale * kX[c], dy = b - scale * kY[c];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
    STRIX_R275_CODER_HD static Group encode(const Pairs& pairs) {
        Group group{};
        if (!pairs.scale) return group;
        group.scale = pairs.scale;
        STRIX_R275_CODER_UNROLL
        for (unsigned strip = 0; strip < 8U; ++strip)
            STRIX_R275_CODER_UNROLL
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned code = pairs.code[4U * strip + j];
                group.words[strip / 2U] |= (code & 15U) << (8U * j + 4U * (strip & 1U));
                group.mask |= ((code >> 4U) & 1U) << (8U * j + strip);
            }
        return group;
    }
    // The code bytes of one lane (its scale field is the tile's, written by the caller).
    STRIX_R275_CODER_HD static void store(std::uint8_t* tile, unsigned lane, const Group& group) {
        STRIX_R275_CODER_UNROLL
        for (unsigned w = 0; w < 4U; ++w)
            STRIX_R275_CODER_UNROLL
            for (unsigned b = 0; b < 4U; ++b)
                tile[kNibbleBytes * lane + 4U * w + b] = static_cast<std::uint8_t>(group.words[w] >> (8U * b));
        STRIX_R275_CODER_UNROLL
        for (unsigned b = 0; b < 4U; ++b) tile[kMaskOffset + kMaskBytes * lane + b] = static_cast<std::uint8_t>(group.mask >> (8U * b));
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
inline constexpr std::string_view kIntegerIdentity = "rot-lut275-h64-pair-a8g64-v1";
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

}  // namespace strix::core::rot_lut275

#undef STRIX_R275_HD
#undef STRIX_R275_CODER_HD
#undef STRIX_R275_CODER_UNROLL
