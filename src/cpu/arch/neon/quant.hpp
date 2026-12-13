#pragma once
// Both Arm ISA units instantiate this decoder. Only the integer dot operation
// differs. Each 32-byte group has its own FP32 scale and reduction position.
#include "cpu/arch/neon/widen.hpp"
#include "cpu/core/q8_product.hpp"
#include "cpu/core/routed_expert_kernels.hpp"
#include "strix/weight/formats/ggml_exact.hpp"

namespace strix::cpu::arch::neon {
namespace {

using i8 = std::int8_t;
using i32 = std::int32_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using expert::detail::kMaxAssign;

struct Group {
    int8x16_t lo, hi;
    static Group load(const i8* p) { return {vld1q_s8(p), vld1q_s8(p + 16)}; }
};

struct Widen {
    static int32x4_t partial(Group w, Group x) {
        // Even a pair of (-128)*(-128) needs 17 signed bits. Widen before
        // adding pairs, including for the last two lanes in each half.
        auto sum = vpaddlq_s16(vmull_s8(vget_low_s8(w.lo), vget_low_s8(x.lo)));
        sum = vpadalq_s16(sum, vmull_high_s8(w.lo, x.lo));
        sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(w.hi), vget_low_s8(x.hi)));
        return vpadalq_s16(sum, vmull_high_s8(w.hi, x.hi));
    }
};

template <class Dot>
struct Q8Dot {
    static Group load(const i8* p) { return Group::load(p); }
    static i32 product(Group w, Group x) { return vaddvq_s32(Dot::partial(w, x)); }
};

inline float scale(const u8* p) {
    return weight::ieee_half::decode(weight::ggml_exact::load16(p));
}

// K blocks store four 6-bit factors followed by four packed across two planes.
// Only the low four bytes of each 8-byte load contribute. All loads are inside the block.
struct Factors {
    float32x4_t lo, hi;
};
template <bool Minimum>
inline Factors factors(const u8* block) {
    const auto first = vld1_u8(block + (Minimum ? 8 : 4));
    const auto packed = vld1_u8(block + 12);
    const auto tail = Minimum ? vshr_n_u8(packed, 4) : vand_u8(packed, vdup_n_u8(15));
    const auto lo = vand_u8(first, vdup_n_u8(63));
    const auto hi = vorr_u8(tail, vshl_n_u8(vshr_n_u8(first, 6), 4));
    const auto d = vdupq_n_f32(scale(block + (Minimum ? 2 : 0)));
    const auto widen = [](uint8x8_t v) { return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v)))); };
    return {vmulq_f32(d, widen(lo)), vmulq_f32(d, widen(hi))};
}

template <bool Q5K>
inline void unpack_gate(const u8* w, Group* q) {
    const auto* packed = w + (Q5K ? 48 : 16);
    for (unsigned p = 0; p < 4; ++p) {
        const auto half = [&](unsigned offset, int8x16_t& lo, int8x16_t& hi) {
            const auto nibble = vld1q_u8(packed + 32 * p + offset);
            auto low = vandq_u8(nibble, vdupq_n_u8(15));
            auto high = vshrq_n_u8(nibble, 4);
            if constexpr (Q5K) {
                const auto bits = vld1q_u8(w + 16 + offset);
                const auto fifth = [=](unsigned j) {
                    const auto mask = vdupq_n_u8(static_cast<u8>(1U << j));
                    return vandq_u8(vtstq_u8(bits, mask), vdupq_n_u8(16));
                };
                low = vorrq_u8(low, fifth(2 * p));
                high = vorrq_u8(high, fifth(2 * p + 1));
            }
            lo = vreinterpretq_s8_u8(low);
            hi = vreinterpretq_s8_u8(high);
        };
        half(0, q[2 * p].lo, q[2 * p + 1].lo);
        half(16, q[2 * p].hi, q[2 * p + 1].hi);
    }
}

inline Group unpack_q51(const u8* w) {
    const auto packed = vld1q_u8(w + 8);
    const auto bits = vld1q_u8(w + 4);  // table indices select only the four high-bit bytes
    const auto mask = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
    const auto fifth = [&](unsigned offset) {
        const auto indices = vcombine_u8(vdup_n_u8(static_cast<u8>(offset)), vdup_n_u8(static_cast<u8>(offset + 1)));
        return vandq_u8(vtstq_u8(vqtbl1q_u8(bits, indices), mask), vdupq_n_u8(16));
    };
    return {vreinterpretq_s8_u8(vorrq_u8(vandq_u8(packed, vdupq_n_u8(15)), fifth(0))),
            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(packed, 4), fifth(2)))};
}

inline float finish(float32x4_t sums) {
    const auto pairs = vpadd_f32(vget_low_f32(sums), vget_high_f32(sums));
    return vget_lane_f32(pairs, 0) + vget_lane_f32(pairs, 1);
}

template <class Dot>
struct Rows {
    static float32x4_t dot4(const Group* q, const i8* x) {
        const auto a = Dot::partial(q[0], Group::load(x));
        const auto b = Dot::partial(q[1], Group::load(x + 32));
        const auto c = Dot::partial(q[2], Group::load(x + 64));
        const auto d = Dot::partial(q[3], Group::load(x + 96));
        return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
    }

    template <bool Q5K, unsigned N>
    static void gate(const u8* w, u32 blocks, const expert::RowA8* const* rows, u32 count, float* out) {
        const u32 n = N ? N : count;
        float32x4_t acc[N ? N : kMaxAssign]{};
        for (u32 b = 0; b < blocks; ++b, w += expert::detail::kGateBlockBytes[Q5K]) {
            Group q[8];
            unpack_gate<Q5K>(w, q);
            const auto d = factors<false>(w);
            const auto m = factors<true>(w);
            for (u32 a = 0; a < n; ++a) {
                const auto& row = *rows[a];
                const auto four = [&](u32 j, float32x4_t scale_d, float32x4_t scale_m) {
                    const auto g = 8 * b + j;
                    const auto dots = dot4(q + j, row.codes + 32 * g);
                    const auto sums = vcvtq_f32_s32(vld1q_s32(row.sums + g));
                    const auto value = vsubq_f32(vmulq_f32(scale_d, dots), vmulq_f32(scale_m, sums));
                    return vmulq_f32(vld1q_f32(row.deltas + g), value);
                };
                const auto x = four(0, d.lo, m.lo);
                const auto y = four(4, d.hi, m.hi);
                acc[a] = vaddq_f32(acc[a], vpaddq_f32(x, y));
            }
        }
        for (u32 a = 0; a < n; ++a) out[a] = finish(acc[a]);
    }

    template <bool Q51, unsigned N>
    static void down(const u8* w, u32 groups, const i8* const* codes, const float* const* deltas,
                     const i32* const* sums, u32 count, float* out) {
        constexpr auto bytes = expert::detail::kDownBlockBytes[!Q51];
        const u32 n = N ? N : count;
        float32x4_t acc[N ? N : kMaxAssign]{};
        for (u32 g = 0; g < groups; g += 4, w += 4 * bytes) {
            Group q[4];
            std::uint16_t d[4], m[4];
            for (u32 j = 0; j < 4; ++j) {
                const auto* block = w + j * bytes;
                d[j] = weight::ggml_exact::load16(block);
                if constexpr (Q51) {
                    m[j] = weight::ggml_exact::load16(block + 2);
                    q[j] = unpack_q51(block);
                } else {
                    q[j] = Group::load(reinterpret_cast<const i8*>(block + 2));
                }
            }
            const auto scales = half4(vld1_u16(d));
            float32x4_t offsets{};
            if constexpr (Q51) offsets = half4(vld1_u16(m));
            for (u32 a = 0; a < n; ++a) {
                auto value = vmulq_f32(scales, dot4(q, codes[a] + 32 * g));
                if constexpr (Q51) {
                    const auto s = vcvtq_f32_s32(vld1q_s32(sums[a] + g));
                    value = vaddq_f32(value, vmulq_f32(offsets, s));
                }
                acc[a] = vaddq_f32(acc[a], vmulq_f32(vld1q_f32(deltas[a] + g), value));
            }
        }
        for (u32 a = 0; a < n; ++a) out[a] = finish(acc[a]);
    }
};

}  // namespace
}  // namespace strix::cpu::arch::neon
