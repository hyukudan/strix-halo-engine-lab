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

// GDP with three reflections, K=128 and V=64 per head. The six weights
// share one dense Act. Only the combined beta/alpha range must tile evenly.
enum Projection : unsigned { q, k, v, beta, alpha, gate, count };

template<unsigned Heads>
struct Layout {
    static_assert(Heads > 0 && Heads <= 0xffffffffU / 772U && Heads % 8U == 0);
    static constexpr unsigned rows = Heads * 772U;
    static constexpr unsigned tiles = rows / 16U;

    struct Slice {
        unsigned first, size;

        // Both planes retain the parent stride. In particular alpha starts
        // halfway through a tile for 24 heads, including its swizzled steps.
        STRIX_GDP6_A4_HD std::size_t code_byte(unsigned local, unsigned input) const {
            return iu4a4_rot::pack_byte(input, first + local, rows);
        }
        STRIX_GDP6_A4_HD constexpr std::size_t step(unsigned local, unsigned block) const {
            return iu4a4_dense::step_index(block, first + local, rows);
        }
    };

    STRIX_GDP6_A4_HD static constexpr Slice slice(unsigned p) {
        constexpr unsigned offsets[] = {0, 128, 512, 704, 707, 708, 772};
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

        STRIX_GDP6_A4_HD float requantise(unsigned row, unsigned block, unsigned n, std::uint8_t* dst) const {
            const unsigned p = projection(row);
            const unsigned local = row - slice(p).first;
            const auto read = [&](unsigned i) { return value(p, local, block * iu4a4_rot::kBlock + i); };
            return iu4a4_rot::requantise_values(read, block, row, n, dst, rule);
        }
    };

    static bool fits(unsigned in, std::span<std::uint8_t> codes, std::span<float> steps) {
        return iu4a4_rot::dense_shape(in, rows) && codes.data() && steps.data() &&
               codes.size() / rows >= in / 2U && steps.size() / rows >= in / iu4a4_rot::kBlock &&
               reinterpret_cast<std::uintptr_t>(codes.data()) % 16U == 0 &&
               reinterpret_cast<std::uintptr_t>(steps.data()) % 16U == 0;
    }

    // Host pack into caller-owned disjoint planes. All slice code starts
    // are 16-byte aligned, as are the first steps (multiples of four floats).
    template<class Value>
    static bool pack(const Source<Value>& src, unsigned in, std::span<std::uint8_t> codes, std::span<float> steps) {
        if (!fits(in, codes, steps)) return false;
        for (unsigned b = 0; b < in / iu4a4_rot::kBlock; ++b)
            for (unsigned r = 0; r < rows; ++r)
                steps[iu4a4_dense::step_index(b, r, rows)] = src.requantise(r, b, rows, codes.data());
        return true;
    }
};

// One physical GEMM segment: beta and alpha share a tile. Consumers use
// slice(p) for packed weights and output(p) for the strided FP32 result.
struct T2 : Layout<24> {
    static constexpr iu4a4_projections::Layout physical(unsigned in) {
        constexpr unsigned widths[] = {rows};
        return iu4a4_projections::make_layout(in, widths);
    }

    struct View {
        float* data;
        unsigned width, stride;
    };

    static bool fits_output(std::span<float> y, unsigned tokens) {
        return tokens && y.data() && y.size() / rows >= tokens &&
               reinterpret_cast<std::uintptr_t>(y.data()) % 16U == 0;
    }

    // y is the base of a validated [tokens][rows] output.
    STRIX_GDP6_A4_HD static constexpr View output(float* y, unsigned p) {
        const auto s = slice(p);
        return y && s.size ? View{y + s.first, s.size, rows} : View{};
    }
};

}  // namespace strix::core::iu4a4_gdp6

#undef STRIX_GDP6_A4_HD
