#pragma once

#include "core/integer_math.hpp"
#include "cpu/weight/source.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <stdexcept>

namespace strix::cpu {

#if defined(STRIX_WFMT_CAPTURE)
namespace weight_capture {
extern thread_local weight::cpu::PartialSink sink;
extern thread_local void* user;
}
#endif

namespace detail {

inline void publish_q8(const Q8a8View& v, std::size_t row, std::size_t output, float (&lanes)[product_lanes]) {
#if defined(STRIX_WFMT_CAPTURE)
    if (weight_capture::sink) weight_capture::sink(lanes, product_lanes, weight_capture::user);
#endif
    const auto product = core::integer_math::tree32(lanes);
    auto& y = v.out[row * v.out_stride + output];
    y = v.accumulate ? y + product : product;
}

// Independent output rows share a signed activation group. Only the integer dot changes
// with ISA. Both byte operands may be -128, so pairwise saturation/sign tricks are unsafe.
template<class Dot, unsigned Outputs>
inline void q8_tile(const Q8a8View& v, std::size_t row, std::size_t first) {
    using Source = weight::cpu::Q8RawSource<weight::cpu::CpuTree32>;
    const Source source{v.weight, v.row_bytes};
    float lanes[Outputs][product_lanes]{};
    for (std::size_t g = 0; g < v.in / q8_0_group; ++g) {
        const auto x = Dot::load(v.codes + row * v.x_stride + g * q8_0_group);
        const float delta = v.deltas[row * (v.x_stride / q8_0_group) + g];
        for (unsigned j = 0; j < Outputs; ++j) {
            const auto* block = source.block(first + j, g);
            const auto scale = weight::ieee_half::decode(weight::Q8Storage::scale_bits(block));
            const auto* codes = reinterpret_cast<const std::int8_t*>(block + weight::Q8Storage::scale_bytes);
            const auto dot = Dot::product(Dot::load(codes), x);
            lanes[j][g % product_lanes] += core::integer_math::product(dot, scale, delta);
        }
    }
    for (unsigned j = 0; j < Outputs; ++j) publish_q8(v, row, first + j, lanes[j]);
}

template<class Dot>
void q8_tree32(const Q8a8View& v) {
    if (v.in % q8_0_group != 0U)
        throw std::invalid_argument("CPU Q8_0 product width must be a multiple of 32");
    for (std::size_t row = 0; row < v.rows; ++row) {
        std::size_t o = 0;
        for (; o + 4 <= v.count; o += 4) q8_tile<Dot, 4>(v, row, o);
        for (; o < v.count; ++o) q8_tile<Dot, 1>(v, row, o);
    }
}

}  // namespace detail
}  // namespace strix::cpu
