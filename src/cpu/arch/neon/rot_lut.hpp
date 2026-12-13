#pragma once

#include "cpu/arch/neon/quant.hpp"
#include "cpu/core/rot_lut_product.hpp"

namespace strix::cpu::arch::neon {
namespace {

template <class Dot>
struct RotLut {
    int8x16x4_t tables;
    explicit RotLut(const i8* levels) : tables(vld1q_s8_x4(levels)) {}

    template <unsigned Bits>
    Group load(const u8* tile, unsigned g) const {
        const auto p = vld1q_u8(tile + g * 16);
        const auto codes = vzipq_u8(vandq_u8(p, vdupq_n_u8(15)), vshrq_n_u8(p, 4));
        if constexpr (Bits == 4) {
            return {vqtbl1q_s8(tables.val[0], codes.val[0]), vqtbl1q_s8(tables.val[0], codes.val[1])};
        } else {
            const auto* high = tile + weight::rot_lut::Lut6Storage::low_bytes + g * 8;
            const auto plane = vmovl_u8(vld1_u8(high));
            const auto combine = [](uint8x16_t low, uint16x4_t packed) {
                const auto q = vmovl_u16(packed);
                const auto h = vandq_u32(vorrq_u32(q, vshlq_n_u32(q, 12)), vdupq_n_u32(0xf000f));
                const auto bank = vandq_u32(vorrq_u32(vshlq_n_u32(h, 4), vshlq_n_u32(h, 10)), vdupq_n_u32(0x30303030));
                return vorrq_u8(low, vreinterpretq_u8_u32(bank));
            };
            return {vqtbl4q_s8(tables, combine(codes.val[0], vget_low_u16(plane))),
                    vqtbl4q_s8(tables, combine(codes.val[1], vget_high_u16(plane)))};
        }
    }

    static int dot(Group w, const i8* x) { return Q8Dot<Dot>::product(w, Group::load(x)); }
};

}  // namespace
}  // namespace strix::cpu::arch::neon
