#pragma once

#include "iu4a4_dense_types.hpp"
#include "iu4a4_rot.hpp"

#include "iu4a4_projection_layout.hpp"

#include <span>

#if defined(__HIPCC__)
#define STRIX_GDP6_A4_HD __host__ __device__
#else
#define STRIX_GDP6_A4_HD
#endif

namespace strix::core::iu4a4_gdp6 {

// Projection-major rows. Input width is a property of the physical image,
// independent of the number of local query channels.
enum Projection : unsigned { q, k, v, beta, alpha, gate, count };

// Source rows are local to each plane. Tile addresses use the parent image row.
template<class Value>
STRIX_GDP6_A4_HD inline float pack_block(const Value& value, unsigned p, unsigned local, unsigned block,
                                         unsigned row, unsigned n, auto dst, iu4a4_rot::WeightRule rule) {
    const unsigned start = block * iu4a4_rot::kBlock;
    if constexpr (requires { value.bf16_block(p, local, start); }) {
        return iu4a4_rot::requantise_bf16(value.bf16_block(p, local, start), block, row, n, dst, rule);
    } else {
        const auto read = [&](unsigned i) { return value(p, local, start + i); };
        return iu4a4_rot::requantise_values(read, block, row, n, dst, rule);
    }
}

template<unsigned Heads, unsigned K = 128, unsigned V = 64, unsigned R = 3>
struct Layout {
    static constexpr unsigned heads = Heads, key_width = K, value_width = V, reflections = R;

    static constexpr bool supported() {
        if constexpr ((Heads != 12 && Heads != 20 && Heads != 24 && Heads != 40) || !K || !V || !R)
            return false;
        // Bound each factor before multiplying. Only beta/alpha may share a tile.
        constexpr auto channels = std::uint64_t{K} + V + 1U;
        constexpr auto copies = std::uint64_t{R} + 1U;
        return channels <= 0xffffffffU / (Heads ? Heads : 1U) / copies &&
               Heads * K % 16U == 0 && Heads * V % 16U == 0 && Heads * copies % 16U == 0;
    }
    static constexpr unsigned rows = supported() ? Heads * (K + V + 1U) * (R + 1U) : 0U;
    static constexpr unsigned tiles = rows / 16U;

    struct Slice {
        unsigned first, size;

        // Both planes retain the parent stride. A vector load at the first
        // step requires this additional check. Alpha at lane 4 or 12 (12/20
        // heads) is scalar-addressable but only the parent tile is loaded.
        STRIX_GDP6_A4_HD constexpr bool aligned_start() const {
            return size && first % 4U == 0 && step(0, 0) % 4U == 0;
        }
        STRIX_GDP6_A4_HD std::size_t code_byte(unsigned local, unsigned input) const {
            return iu4a4_rot::pack_byte(input, first + local, rows);
        }
        STRIX_GDP6_A4_HD constexpr std::size_t step(unsigned local, unsigned block) const {
            return iu4a4_dense::step_index(block, first + local, rows);
        }
    };

    STRIX_GDP6_A4_HD static constexpr Slice slice(unsigned p) {
        if constexpr (!rows) return {};
        constexpr unsigned keys = K + R * K;
        constexpr unsigned values = keys + R * V;
        constexpr unsigned offsets[] = {0, K, keys, values, values + R, values + R + 1U, values + R + 1U + V};
        return p < count ? Slice{Heads * offsets[p], Heads * (offsets[p + 1] - offsets[p])}
                         : Slice{rows, 0};
    }

    STRIX_GDP6_A4_HD static constexpr unsigned projection(unsigned row) {
        unsigned p = 0;
        while (p < count && row >= slice(p + 1).first) ++p;
        return p;
    }

    // Value(projection, local row, input) reads the original weight.
    // Pass Source directly to iu4a4_dense::enqueue_requantise_source with
    // n = rows. The dense builder writes step_index(block, row, rows).
    template<class Value>
    struct Source {
        Value value;
        iu4a4_rot::WeightRule rule = iu4a4_rot::WeightRule::amax;

        STRIX_GDP6_A4_HD float requantise(unsigned row, unsigned block, unsigned n, auto dst) const {
            const unsigned p = projection(row);
            const unsigned local = row - slice(p).first;
            return pack_block(value, p, local, block, row, n, dst, rule);
        }
    };

    static bool fits(unsigned in, std::span<std::uint8_t> codes, std::span<float> steps) {
        const auto image = physical(in);
        if (!image.admitted() || !codes.data() || !steps.data() ||
            codes.size() < image.weight_code_bytes() || steps.size_bytes() < image.weight_step_bytes())
            return false;
        const auto c = reinterpret_cast<std::uintptr_t>(codes.data());
        const auto t = reinterpret_cast<std::uintptr_t>(steps.data());
        if (c % 16U || t % 16U) return false;
        return c < t ? t - c >= image.weight_code_bytes() : c - t >= image.weight_step_bytes();
    }

    // Pack full parent tiles, never a rebased beta or alpha plane.
    template<class Value>
    static bool pack(const Source<Value>& src, unsigned in, std::span<std::uint8_t> codes, std::span<float> steps) {
        if (!fits(in, codes, steps)) return false;
        for (unsigned b = 0; b < in / iu4a4_rot::kBlock; ++b)
            for (unsigned r = 0; r < rows; ++r)
                steps[iu4a4_dense::step_index(b, r, rows)] = src.requantise(r, b, rows, codes.data());
        return true;
    }

    // One segment, including the tile shared by beta and alpha.
    static constexpr iu4a4_projections::Layout physical(unsigned in) {
        constexpr unsigned widths[] = {rows};
        const auto image = iu4a4_projections::make_layout(in, widths);
        if (!image.admitted() || rows > SIZE_MAX / image.in ||
            std::uint64_t{rows} * (image.in / iu4a4_rot::kBlock) > 0xffffffffULL * 256U)
            return {};
        return image;
    }

    struct View {
        float* data;
        unsigned width, stride;
    };

    static bool fits_output(std::span<float> y, unsigned tokens) {
        return tokens && tokens <= 0xfffffff0U && y.data() && rows && y.size() / tokens >= rows &&
               reinterpret_cast<std::uintptr_t>(y.data()) % 16U == 0;
    }

    // y is the base of a validated [tokens][rows] output.
    STRIX_GDP6_A4_HD static constexpr View output(float* y, unsigned p) {
        const auto s = slice(p);
        return y && s.size ? View{y + s.first, s.size, rows} : View{};
    }
};

using T2 = Layout<24>;

// Each input is a separate row-major G64 image with a trailing FP16 scale plane.
struct G64Values {
    const std::uint8_t* codes[count]{};
    const std::uint16_t* scales[count]{};
    unsigned in = 0;

    STRIX_GDP6_A4_HD float operator()(unsigned p, unsigned row, unsigned i) const {
        return iu4a4_rot::row_major_g64_value(codes[p], scales[p], std::size_t(row) * in + i);
    }

    bool bind(unsigned p, unsigned rows, std::span<const std::uint8_t> bytes) {
        const auto slice = T2::slice(p);
        if (!T2::physical(in).admitted() || !slice.aligned_start() || rows != slice.size ||
            !bytes.data() || reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(std::uint16_t))
            return false;
        const auto elements = std::size_t(rows) * in;
        if (bytes.size() < elements / 2U + elements / 64U * sizeof(std::uint16_t)) return false;
        codes[p] = bytes.data();
        scales[p] = reinterpret_cast<const std::uint16_t*>(bytes.data() + elements / 2U);
        return true;
    }
};

struct Bf16Values {
    const std::uint16_t* planes[count]{};
    unsigned in = 0;

    STRIX_GDP6_A4_HD const std::uint16_t* bf16_block(unsigned p, unsigned row, unsigned start) const {
        return planes[p] + std::size_t(row) * in + start;
    }

    bool bind(unsigned p, unsigned rows, std::span<const std::uint8_t> bytes) {
        if (p >= count || !T2::physical(in).admitted() || rows != T2::slice(p).size ||
            !bytes.data() || reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(std::uint16_t) ||
            bytes.size() / sizeof(std::uint16_t) < std::size_t(rows) * in) return false;
        planes[p] = reinterpret_cast<const std::uint16_t*>(bytes.data());
        return true;
    }
};

// T2 gates share tile 4. Read each plane locally but rotate and
// address the destination with the full 96-row pitch.
template<class Value>
struct BetaAlphaSource {
    static constexpr unsigned split = T2::slice(beta).size;
    static constexpr unsigned rows = split + T2::slice(alpha).size;
    Value value;
    iu4a4_rot::WeightRule rule = iu4a4_rot::WeightRule::amax;

    STRIX_GDP6_A4_HD static constexpr unsigned plane(unsigned col) { return col < split ? beta : alpha; }
    STRIX_GDP6_A4_HD static constexpr unsigned local(unsigned col) { return col < split ? col : col - split; }

    STRIX_GDP6_A4_HD float requantise(unsigned row, unsigned block, unsigned n, auto dst) const {
        return pack_block(value, plane(row), local(row), block, row, n, dst, rule);
    }
};

using BetaAlpha = BetaAlphaSource<G64Values>;

}  // namespace strix::core::iu4a4_gdp6

#undef STRIX_GDP6_A4_HD
