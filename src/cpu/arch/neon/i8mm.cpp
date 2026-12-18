#if defined(STRIX_CPU_ARM_I8MM) && (defined(__aarch64__) || defined(_M_ARM64))

#include "cpu/arch/neon/quant.hpp"

namespace strix::cpu::arch::neon {
namespace {
// Two 8-byte rows by two 8-byte columns. Four steps cover exactly one
// 32-code group. Only the integer dot crosses an instruction boundary.
inline int32x4_t four_dots(const i8* a, const i8* b, const i8* c, const i8* d) {
    auto acc = vdupq_n_s32(0);
    for (unsigned j = 0; j < 32; j += 8) {
        const auto x = vcombine_s8(vld1_s8(a + j), vld1_s8(b + j));
        const auto w = vcombine_s8(vld1_s8(c + j), vld1_s8(d + j));
        acc = vmmlaq_s32(acc, x, w);
    }
    return acc;
}

void pair(const Q8a8View& v, std::size_t row, std::size_t output, unsigned first, unsigned end) {
    using Source = weight::cpu::Q8RawSource<weight::cpu::CpuTree32>;
    const Source source{v.weight, v.row_bytes};
    float lanes[2][2][product_lanes]{};
    for (std::size_t g = 0; g < v.in / q8_0_group; ++g) {
        const auto* x = v.codes + row * v.x_stride + g * q8_0_group;
        const auto* a = source.block(output, g);
        const auto* b = source.block(output + 1, g);
        const auto* wa = reinterpret_cast<const i8*>(a + weight::Q8Storage::scale_bytes);
        const auto* wb = reinterpret_cast<const i8*>(b + weight::Q8Storage::scale_bytes);
        i32 dots[4];
        vst1q_s32(dots, four_dots(x, x + v.x_stride, wa, wb));
        const float scales[]{weight::ieee_half::decode(weight::Q8Storage::scale_bits(a)),
                             weight::ieee_half::decode(weight::Q8Storage::scale_bits(b))};
        for (unsigned r = first; r < end; ++r) {
            const float dx = v.deltas[(row + r) * (v.x_stride / q8_0_group) + g];
            for (unsigned o = 0; o < 2; ++o)
                lanes[r][o][g % product_lanes] += core::integer_math::product(dots[2 * r + o], scales[o], dx);
        }
    }
    for (unsigned r = first; r < end; ++r)
        for (unsigned o = 0; o < 2; ++o) detail::publish_q8(v, row + r, output + o, lanes[r][o]);
}
}  // namespace

void q8_i8mm(const Q8a8View& v, const Stream&) {
    if (v.in % q8_0_group != 0U)
        throw std::invalid_argument("CPU Q8_0 product width must be a multiple of 32");
    unsigned step = 2;
#if defined(STRIX_WFMT_CAPTURE)
    // An observing sink requires the original row-major callback order.
    // Revisit a pair rather than allocating a complete row of partials.
    if (weight_capture::sink) step = 1;
#endif
    std::size_t row = 0;
    for (; row + 2 <= v.rows; row += 2) {
        for (unsigned r = 0; r < 2; r += step) {
            std::size_t o = 0;
            for (; o + 2 <= v.count; o += 2) pair(v, row, o, r, r + step);
            if (o < v.count)
                for (unsigned a = r; a < r + step; ++a) detail::q8_tile<Q8Dot<Widen>, 1>(v, row + a, o);
        }
    }
    if (row < v.rows) {
        std::size_t o = 0;
        for (; o + 4 <= v.count; o += 4) detail::q8_tile<Q8Dot<Widen>, 4>(v, row, o);
        for (; o < v.count; ++o) detail::q8_tile<Q8Dot<Widen>, 1>(v, row, o);
    }
}

}  // namespace strix::cpu::arch::neon
#endif
