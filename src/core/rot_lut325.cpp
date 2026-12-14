#include "strix/core/rot_lut325.hpp"

#include "core/rot_lut_pair_body.hpp"

#include <limits>

namespace strix::core::rot_lut325 {
namespace {

constexpr unsigned word_offset(unsigned lane, unsigned word) {
    // One 128-bit and one 64-bit load per lane. Both planes start on
    // cache-line boundaries even for a single-tile matrix.
    return word < 4 ? 16 * lane + 4 * word : 16 * kLanes + 8 * lane + 4 * (word - 4);
}

// The 3.25-bit format as the shared bodies read it (core/rot_lut_pair_body.hpp).
struct Format {
    using Shape = rot_lut325::Shape;
    using Group = rot_lut325::Group;
    using Image = rot_lut325::Image;
    static constexpr unsigned kTileBytes = rot_lut325::kTileBytes, kMagic = rot_lut325::kMagic;
    static constexpr unsigned kScaleOffset = rot_lut325::kScaleOffset;
    static constexpr const char* kName = "rot-lut325";
    static constexpr double kSeedRms = 64.0 / 51.0, kSeedPeak = 64.0 / 124.0, kSeedFlat = 64.0 / 12.0, kSeedTail = 64.0 / 41.0;

    static constexpr int level_x(unsigned code) { return rot_lut325::level_x(code); }
    static constexpr int level_y(unsigned code) { return rot_lut325::level_y(code); }
    static constexpr unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 2U : 0U) | (y_negative ? 32U : 0U);
    }
    // At fixed scale each of the four subgrids separates into two binary
    // decisions per coordinate. Only four distances per pair, not 64.
    static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0;
        double distance = std::numeric_limits<double>::infinity();
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned ix = 4 * c + unsigned{2 * a > scale * (kX[4 * c] + kX[4 * c + 1])};
            const unsigned iy = c + 4 * unsigned{2 * b > scale * (kY[c] + kY[c + 4])};
            const double dx = a - scale * kX[ix], dy = b - scale * kY[iy];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = ix | (iy << 2U);
            }
        }
        return code;
    }

    static void store(std::uint8_t* tile, unsigned lane, const Group& group) {
        for (unsigned w = 0; w < 6; ++w)
            for (unsigned b = 0; b < 4; ++b)
                tile[word_offset(lane, w) + b] = static_cast<std::uint8_t>(group.words[w] >> (8 * b));
    }
    static Group load(const std::uint8_t* tile, unsigned lane) {
        Group result{};
        for (unsigned w = 0; w < 6; ++w)
            for (unsigned b = 0; b < 4; ++b) result.words[w] |= unsigned{tile[word_offset(lane, w) + b]} << (8 * b);
        return result;
    }
    static void copy(const std::uint8_t* a, unsigned from, std::uint8_t* b, unsigned to) {
        std::copy_n(a + 16 * from, 16, b + 16 * to);
        std::copy_n(a + 16 * kLanes + 8 * from, 8, b + 16 * kLanes + 8 * to);
    }

    // words[0..2] and words[3..5] each hold four strips. Strips 0..2 of a half are the low six bits of the bytes of
    // one word, the fourth strip is the two high bits of the same bytes of all three.
    static Group encode(const Pairs& pairs) {
        Group group{};
        if (!pairs.scale) return group;
        group.scale = pairs.scale;
        for (unsigned strip = 0; strip < 8; ++strip)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = pairs.code[4 * strip + j] & 63U, base = strip / 4 * 3, s = strip % 4;
                if (s < 3) group.words[base + s] |= code << (8 * j);
                else
                    for (unsigned w = 0; w < 3; ++w) group.words[base + w] |= ((code >> (2 * w)) & 3U) << (8 * j + 6);
            }
        return group;
    }
    static Pairs decode(const Group& group) {
        Pairs pairs{};
        pairs.scale = group.scale;
        for (unsigned h = 0; h < 2; ++h) {
            const auto* w = group.words.data() + 3 * h;
            for (unsigned p = 0; p < 4; ++p) {
                const unsigned v = p == 3 ? fourth(w[0], w[1], w[2]) : w[p];
                for (unsigned j = 0; j < 4; ++j) pairs.code[4 * (4 * h + p) + j] = static_cast<std::uint8_t>((v >> (8 * j)) & 63U);
            }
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

}  // namespace strix::core::rot_lut325
