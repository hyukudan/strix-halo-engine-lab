#pragma once
// rot-lut4-g32-v1 / rot-lut6-g32-v1: the FP16 weight operand of the large-M evaluation formed in registers.
//
// The FP16 evaluation of strix/weight/formats/rot_lut_g32.hpp defines every weight operand as
//   fp16_lut[t << Bits | code] = fp16(float(level(code)) * tier_value(t))      (one FP32 product, RNE to FP16)
// and the no-model kernel (core/lowprec_hip/rot_lut4_g32_kernels.hpp, tile_f16) reads that table from LDS, one 16-bit
// gather per weight. A grouped tile that stages its weight plane in LDS (the K-quant tile's schedule) has no room for
// a gather inside its staging: here the same value comes out of registers.
//   levels  decode8 / decode_group_word (byte selects over the 16-entry codebooks): eight signed level bytes of one
//           stored word, even elements in one word and odd elements in the other;
//   value   float(level byte) * tier_value(t), the table's FP32 product;
//   half    the FP32 -> FP16 conversion of the target (RNE; host: ieee_half::encode_finite, the table's own rounding).
// |level| <= 127 and tier_value(t) <= 1, so every product is finite, below 2^7 and far inside FP16: no entry
// overflows and none is subnormal in FP16 (the smallest is 1 * 2^-3.75).
// The statement below is the device body and the host reference at once; tests/rot_lut_fp16_register_tests.cpp
// enumerates every (tier, code) of both widths against fp16_lut (256 and 1,024 entries), at every element position.
// Model-agnostic. Home: shared (backend-neutral contract).
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROT_LUT_F16_HD __host__ __device__ __forceinline__
#else
#define STRIX_ROT_LUT_F16_HD inline
#endif

namespace strix::weight::rot_lut {

// Bits of fp16(value) for a finite value inside FP16 (the only values this file forms).
STRIX_ROT_LUT_F16_HD std::uint16_t fp16_round_bits(float value) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(value));
#else
    std::uint16_t bits = 0;
    (void)ieee_half::encode_finite(value, bits);
    return bits;
#endif
}

// The table entry of one signed level byte under a tier (tier = tier_value(t)): the FP32 product, then RNE to FP16.
STRIX_ROT_LUT_F16_HD std::uint16_t fp16_weight_bits(std::int32_t level, float tier) noexcept {
    return fp16_round_bits(static_cast<float>(level) * tier);
}

// Eight FP16 operands of one stored word in ascending K (element j of the word at half j): four little-endian words,
// the 16 bytes a grouped tile stores to its LDS weight row in one write.
struct Fp16Word8 {
    std::uint32_t w[4];
};
// levels: the decode of the word (LevelWords: byte i of even / odd = level of element 2 i / 2 i + 1).
STRIX_ROT_LUT_F16_HD Fp16Word8 fp16_word8(const LevelWords& levels, float tier) noexcept {
    const auto even = static_cast<std::int32_t>(levels.even), odd = static_cast<std::int32_t>(levels.odd);
    Fp16Word8 out{};
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 4U; ++i) {
        // Signed byte i: shift it to the top, arithmetic shift back (i = 3 needs no left shift).
        const std::int32_t e = static_cast<std::int32_t>(static_cast<std::uint32_t>(even) << (24U - 8U * i)) >> 24;
        const std::int32_t o = static_cast<std::int32_t>(static_cast<std::uint32_t>(odd) << (24U - 8U * i)) >> 24;
        out.w[i] = std::uint32_t{fp16_weight_bits(e, tier)} | (std::uint32_t{fp16_weight_bits(o, tier)} << 16U);
    }
    return out;
}

// Word i (0 .. 3) of K32 group g from the group's storage already in registers (decode_group_word's operands), under
// the group's tier nibble: the register form of the eight table reads tile_f16 makes for those elements.
STRIX_ROT_LUT_F16_HD Fp16Word8 fp16_group_word(const std::uint32_t* low, const std::uint32_t* high, unsigned i,
                                              unsigned tier, const Lut4Table& table) noexcept {
    return fp16_word8(decode_group_word(low, high, i, table), tier_value(tier));
}
STRIX_ROT_LUT_F16_HD Fp16Word8 fp16_group_word(const std::uint32_t* low, const std::uint32_t* high, unsigned i,
                                              unsigned tier, const Lut6Table& table) noexcept {
    return fp16_word8(decode_group_word(low, high, i, table), tier_value(tier));
}

}  // namespace strix::weight::rot_lut

#undef STRIX_ROT_LUT_F16_HD
