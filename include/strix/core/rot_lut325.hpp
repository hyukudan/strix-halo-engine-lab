#pragma once

// rot-lut325-h64-pair-v1. One 64-byte-aligned tile is 32 groups of 64
// coefficients. All multibyte fields are little endian. There is no prefix,
// padding, row scale or out-of-band table. See docs/engine/rot-lut325.md.
#include "strix/core/rot_lut_pair.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_R325_HD __host__ __device__
#else
#define STRIX_R325_HD
#endif
// The codebook trait below is device-visible for HIP (the HIP pair coder). CUDA translation units read it on the host
// only: nvcc would need --expt-relaxed-constexpr for the std::array tables and std::numeric_limits it uses.
#if defined(__HIPCC__)
#define STRIX_R325_CODER_HD __host__ __device__
#else
#define STRIX_R325_CODER_HD
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define STRIX_R325_CODER_UNROLL _Pragma("unroll")
#else
#define STRIX_R325_CODER_UNROLL
#endif

namespace strix::core::rot_lut325 {

inline constexpr std::string_view kIdentity = "rot-lut325-h64-pair-v1";
// The rotation, geometry and staged input of every H64 pair format (strix/core/rot_lut_pair.hpp).
using rot_lut_pair::kAlignment, rot_lut_pair::kCodeMax, rot_lut_pair::kGroup, rot_lut_pair::kLanes;
using rot_lut_pair::kMaxInputs, rot_lut_pair::kTileWeights, rot_lut_pair::kUnit;
using rot_lut_pair::fwht64, rot_lut_pair::half_bits, rot_lut_pair::inverse, rot_lut_pair::negative;
using rot_lut_pair::rotate, rot_lut_pair::stage_a8;
using rot_lut_pair::Pairs;
inline constexpr unsigned kCodes = 24, kScaleOffset = kLanes * kCodes;
inline constexpr unsigned kTileBytes = kScaleOffset + 2 * kLanes;
inline constexpr unsigned kMagic = 0x01353252U;  // R25, revision 1
inline constexpr double kBitsPerWeight = 8.0 * kTileBytes / kTileWeights;
struct alignas(kAlignment) Tile {
    std::uint8_t bytes[kTileBytes];
};
static_assert(sizeof(Tile) == 832 && alignof(Tile) == kAlignment && kBitsPerWeight == 3.25);

// A contiguous [experts, rows, columns] bank; dense matrices have one expert.
using Shape = rot_lut_pair::Shape<kTileBytes>;

// Coordinate X is indexed by pair bits 0..3, Y by bits 2..5. Shared
// bits 2..3 select a Cartesian subgrid, the other four select magnitudes
// and signs within it. These are levels in units of 1/64.
inline constexpr std::array<std::int8_t, 16> kX{
    11, 53, -11, -53, 29, 87, -29, -87, 12, 40, -12, -40, 72, 119, -72, -119};
inline constexpr std::array<std::int8_t, 16> kY{
    34, 35, 12, 13, 89, 124, 60, 64, -34, -35, -12, -13, -89, -124, -60, -64};
// A pair code is the six bits themselves: 64 points, signs included.
inline constexpr unsigned kPairCodes = 64;
// Host tables (the device walks read their own register copies of kX / kY).
constexpr int level_x(unsigned code) { return kX[code & 15U]; }
constexpr int level_y(unsigned code) { return kY[code >> 2U]; }

// Four pairs in parallel. Each byte of a,b,c holds one six-bit pair and
// two bits of a fourth. The result has four six-bit selectors in byte lanes.
STRIX_R325_HD constexpr std::uint32_t fourth(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    return ((a >> 6U) & 0x03030303U) | ((b >> 4U) & 0x0c0c0c0cU) | ((c >> 2U) & 0x30303030U);
}

// Independent one-group coder. words[0..2] and words[3..5] each encode
// four strips of 8 values. In strip p, pair j gives positions j and j+4.
struct Group {
    std::array<std::uint32_t, 6> words{};
    std::uint16_t scale{};  // positive finite binary16, low three bits zero
};
// The 3.25-bit codebook and lane bytes as host and device coders read them (strix/core/rot_lut_pair_fit.hpp).
// Byte offset of word w of a lane: one 128-bit and one 64-bit load per lane. Both planes start on cache-line
// boundaries even for a single-tile matrix.
STRIX_R325_HD constexpr unsigned word_offset(unsigned lane, unsigned word) {
    return word < 4U ? 16U * lane + 4U * word : 16U * kLanes + 8U * lane + 4U * (word - 4U);
}
struct PairCodebook {
    using Group = rot_lut325::Group;
    static constexpr unsigned kTileBytes = rot_lut325::kTileBytes, kMagic = rot_lut325::kMagic;
    using Shape = rot_lut_pair::Shape<kTileBytes>;
    static constexpr unsigned kScaleOffset = rot_lut325::kScaleOffset;
    static constexpr const char* kName = "rot-lut325";
    static constexpr double kSeedRms = 64.0 / 51.0, kSeedPeak = 64.0 / 124.0, kSeedFlat = 64.0 / 12.0, kSeedTail = 64.0 / 41.0;

    STRIX_R325_CODER_HD static constexpr int level_x(unsigned code) { return rot_lut325::level_x(code); }
    STRIX_R325_CODER_HD static constexpr int level_y(unsigned code) { return rot_lut325::level_y(code); }
    STRIX_R325_CODER_HD static constexpr unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 2U : 0U) | (y_negative ? 32U : 0U);
    }
    // At fixed scale each of the four subgrids separates into two binary
    // decisions per coordinate. Only four distances per pair, not 64.
    STRIX_R325_CODER_HD static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0;
        double distance = std::numeric_limits<double>::infinity();
        STRIX_R325_CODER_UNROLL
        for (unsigned c = 0; c < 4U; ++c) {
            const unsigned ix = 4U * c + unsigned{2 * a > scale * (kX[4U * c] + kX[4U * c + 1U])};
            const unsigned iy = c + 4U * unsigned{2 * b > scale * (kY[c] + kY[c + 4U])};
            const double dx = a - scale * kX[ix], dy = b - scale * kY[iy];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = ix | (iy << 2U);
            }
        }
        return code;
    }
    // words[0..2] and words[3..5] each hold four strips. Strips 0..2 of a half are the low six bits of the bytes of
    // one word, the fourth strip is the two high bits of the same bytes of all three.
    STRIX_R325_CODER_HD static Group encode(const Pairs& pairs) {
        Group group{};
        if (!pairs.scale) return group;
        group.scale = pairs.scale;
        STRIX_R325_CODER_UNROLL
        for (unsigned strip = 0; strip < 8U; ++strip)
            STRIX_R325_CODER_UNROLL
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned code = pairs.code[4U * strip + j] & 63U, base = strip / 4U * 3U, s = strip % 4U;
                if (s < 3U) group.words[base + s] |= code << (8U * j);
                else
                    STRIX_R325_CODER_UNROLL
                    for (unsigned w = 0; w < 3U; ++w) group.words[base + w] |= ((code >> (2U * w)) & 3U) << (8U * j + 6U);
            }
        return group;
    }
    // The code bytes of one lane (its scale field is the tile's, written by the caller).
    STRIX_R325_CODER_HD static void store(std::uint8_t* tile, unsigned lane, const Group& group) {
        STRIX_R325_CODER_UNROLL
        for (unsigned w = 0; w < 6U; ++w)
            STRIX_R325_CODER_UNROLL
            for (unsigned b = 0; b < 4U; ++b)
                tile[word_offset(lane, w) + b] = static_cast<std::uint8_t>(group.words[w] >> (8U * b));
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

// Integer evaluation, its own arithmetic identity over the same image.
// The input is staged by rot_lut_pair::stage_a8 (64 signed bytes and one
// FP32 step per rotated group). A group contributes
// fma(float(sum level * code), weight scale * step, lane sum), where the
// integer sum is exact and the weight scale is the stored binary16 value
// times 1/64. Lanes and their XOR tree are those of gemv. Every output
// depends on its own input row and expert only.
inline constexpr std::string_view kIntegerIdentity = "rot-lut325-h64-pair-a8g64-v1";
// The 64 signed levels of one group in ascending local column order.
void levels(const Group& group, std::span<std::int8_t, kGroup> out);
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
#undef STRIX_R325_CODER_HD
#undef STRIX_R325_CODER_UNROLL
