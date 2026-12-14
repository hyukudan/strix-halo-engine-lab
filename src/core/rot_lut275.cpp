#include "strix/core/rot_lut275.hpp"

#include "core/rot_lut_pair_body.hpp"

#include <limits>

namespace strix::core::rot_lut275 {
namespace {

// The 2.75-bit format as the shared bodies read it (core/rot_lut_pair_body.hpp).
struct Format {
    using Shape = rot_lut275::Shape;
    using Group = rot_lut275::Group;
    using Image = rot_lut275::Image;
    static constexpr unsigned kTileBytes = rot_lut275::kTileBytes, kMagic = rot_lut275::kMagic;
    static constexpr unsigned kScaleOffset = rot_lut275::kScaleOffset;
    static constexpr const char* kName = "rot-lut275";
    // Start scales: the usage-weighted RMS level of the codebook, its top level, the diagonal point of a flat
    // magnitude vector, and a wider grid for the tails.
    static constexpr double kSeedRms = 64.0 / kRmsLevel, kSeedPeak = 64.0 / kTopLevel, kSeedFlat = 64.0 / kFlatLevel,
                            kSeedTail = 64.0 / (0.8 * kRmsLevel);

    static constexpr int level_x(unsigned code) { return rot_lut275::level_x(code); }
    static constexpr int level_y(unsigned code) { return rot_lut275::level_y(code); }
    static constexpr unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 8U : 0U) | (x_negative != y_negative ? 16U : 0U);
    }
    // The eight magnitude points, the lowest index on ties.
    static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0;
        double distance = std::numeric_limits<double>::infinity();
        for (unsigned c = 0; c < 8; ++c) {
            const double dx = a - scale * kX[c], dy = b - scale * kY[c];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }

    static void store(std::uint8_t* tile, unsigned lane, const Group& group) {
        for (unsigned w = 0; w < 4; ++w)
            for (unsigned b = 0; b < 4; ++b)
                tile[kNibbleBytes * lane + 4 * w + b] = static_cast<std::uint8_t>(group.words[w] >> (8 * b));
        for (unsigned b = 0; b < 4; ++b) tile[kMaskOffset + kMaskBytes * lane + b] = static_cast<std::uint8_t>(group.mask >> (8 * b));
    }
    static Group load(const std::uint8_t* tile, unsigned lane) {
        Group result{};
        for (unsigned w = 0; w < 4; ++w)
            for (unsigned b = 0; b < 4; ++b) result.words[w] |= unsigned{tile[kNibbleBytes * lane + 4 * w + b]} << (8 * b);
        for (unsigned b = 0; b < 4; ++b) result.mask |= unsigned{tile[kMaskOffset + kMaskBytes * lane + b]} << (8 * b);
        return result;
    }
    static void copy(const std::uint8_t* a, unsigned from, std::uint8_t* b, unsigned to) {
        std::copy_n(a + kNibbleBytes * from, kNibbleBytes, b + kNibbleBytes * to);
        std::copy_n(a + kMaskOffset + kMaskBytes * from, kMaskBytes, b + kMaskOffset + kMaskBytes * to);
    }

    static Group encode(const Pairs& pairs) {
        Group group{};
        if (!pairs.scale) return group;
        group.scale = pairs.scale;
        for (unsigned strip = 0; strip < 8; ++strip)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = pairs.code[4 * strip + j];
                group.words[strip / 2] |= (code & 15U) << (8 * j + 4 * (strip & 1U));
                group.mask |= ((code >> 4U) & 1U) << (8 * j + strip);
            }
        return group;
    }
    static Pairs decode(const Group& group) {
        Pairs pairs{};
        pairs.scale = group.scale;
        for (unsigned strip = 0; strip < 8; ++strip) {
            const std::uint32_t nibbles = strip_nibbles(group.words[strip / 2], strip & 1U);
            for (unsigned j = 0; j < 4; ++j)
                pairs.code[4 * strip + j] =
                    static_cast<std::uint8_t>(((nibbles >> (8 * j)) & 15U) | (((group.mask >> (8 * j + strip)) & 1U) << 4U));
        }
        return pairs;
    }
};

using Body = rot_lut_pair::Body<Format>;

}  // namespace

Group quantize(std::span<const float, kGroup> source) { return Body::quantize(source); }
Group quantize_rotated(std::span<const float, kGroup> rotated) { return Body::quantize_rotated(rotated); }
Group encode(const Pairs& pairs) { return Format::encode(pairs); }
Pairs decode(const Group& group) { return Format::decode(group); }
void unpack_rotated(const Group& group, std::span<float, kGroup> out) { Body::unpack_rotated(group, out); }

void dequantize(const Group& group, std::span<float, kGroup> out) {
    unpack_rotated(group, out);
    inverse(out);
}

Image pack(Shape shape, std::span<const float> source) { return Body::pack(shape, source); }
Image pack_groups(Shape shape, std::span<const Group> groups) { return Body::pack_groups(shape, groups); }
bool valid_tile(Shape s, std::span<const std::uint8_t> tile) { return Body::valid_tile(s, tile); }

View View::open(std::span<const std::uint8_t> data) { return View{Body::open(data), data}; }
Group View::group(unsigned expert, unsigned row, unsigned g) const { return Body::group(shape_, bytes_, expert, row, g); }
void View::unpack(std::span<float> out) const { Body::unpack(shape_, bytes_, out); }

void gemv(View matrix, std::span<const float> x, unsigned inputs, std::span<float> out, unsigned expert) {
    Body::gemv(matrix.shape(), matrix.bytes(), x, inputs, out, expert);
}
void levels(const Group& group, std::span<std::int8_t, kGroup> out) { Body::levels(group, out); }
void gemv_a8(View matrix, std::span<const std::int8_t> codes, std::span<const float> steps, unsigned inputs,
             std::span<float> out, unsigned expert) {
    Body::gemv_a8(matrix.shape(), matrix.bytes(), codes, steps, inputs, out, expert);
}

bool window_fits(Shape source, unsigned expert, unsigned first_row, unsigned rows, unsigned first_group,
                 unsigned groups) noexcept {
    return Body::window_fits(source, expert, first_row, rows, first_group, groups);
}
void window(View matrix, unsigned expert, unsigned first_row, unsigned rows, unsigned first_group,
            unsigned groups, Shape bank, std::span<std::uint8_t> out) {
    Body::window(matrix.shape(), matrix.bytes(), expert, first_row, rows, first_group, groups, bank, out);
}

}  // namespace strix::core::rot_lut275
