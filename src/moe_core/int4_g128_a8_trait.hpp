#pragma once
// Shared HIP device weight trait for native 68-byte/group symmetric INT4 g128 blocks
// (strix/weight/formats/int4_g128.hpp):
//   bytes [0, 4):   little-endian FP32 group scale (exact for all finite BF16/F16/F32 wire scales)
//   bytes [4, 68):  16 little-endian uint32_t words = 128 unsigned offset-8 4-bit nibbles (q = nibble - 8)
//
// Consumes the shared A8 g32 activation image (codes int8[-127..127], deltas float, sums int32):
//   For each 128-weight group G and its four 32-element sub-groups s in {0..3} (g32 = 4*G + s):
//     r_s    = sum_{j=0..31} nibble_{s,j} * a_{s,j}   (exact int32 via v_dot4_i32_iu8 / v_wmma_i32_16x16x16_iu8)
//     diff_s = r_s - 8 * sum_{4*G+s}                  (exact int32, |diff_s| <= 32512)
//     t_s    = delta_{4*G+s} * float(diff_s)
//     term_G = scale_G * ((t_0 + t_1) + (t_2 + t_3))
//
// All loads from 68-byte-strided blocks use 4-byte alignment (__builtin_memcpy) so no misaligned 16B UB occurs.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cstdint>

namespace strix::moe_core::int4_g128_a8 {

inline constexpr unsigned kGroupSize = weight::int4_g128::kGroupSize;           // 128
inline constexpr unsigned kBlockBytes = weight::int4_g128::kRowBlockBytes;      // 68
inline constexpr unsigned kSubGroupWords = 4U;                                  // 4 x uint32 = 32 nibbles = 16 B

// One 32-element sub-group of a 128-weight block plus the block's FP32 scale (5 VGPRs).
struct SubGroup {
    float scale;
    unsigned w0, w1, w2, w3;
};

__device__ __forceinline__ SubGroup load_subgroup(const unsigned char* block68, unsigned sub) {
    SubGroup sg;
    __builtin_memcpy(&sg.scale, block68, sizeof(sg.scale));
    unsigned words[4];
    __builtin_memcpy(words, block68 + 4U + sub * 16U, sizeof(words));
    sg.w0 = words[0];
    sg.w1 = words[1];
    sg.w2 = words[2];
    sg.w3 = words[3];
    return sg;
}

// Unpacks one compressed-tensors uint32 word (8 consecutive offset-8 nibbles) into two consecutive
// u8x4 words: q_lo = (n0, n1, n2, n3) and q_hi = (n4, n5, n6, n7).
__device__ __forceinline__ void unpack_word_u8x4(unsigned packed, unsigned& q_lo, unsigned& q_hi) {
    constexpr unsigned mask = 0x0F0F0F0FU;
    const unsigned even = packed & mask;         // bytes: (n0, n2, n4, n6)
    const unsigned odd = (packed >> 4U) & mask;  // bytes: (n1, n3, n5, n7)
    q_lo = __builtin_amdgcn_perm(odd, even, 0x05010400U);
    q_hi = __builtin_amdgcn_perm(odd, even, 0x07030602U);
}

__device__ __forceinline__ int dot_u8x4(int a_s8x4, unsigned q_u8x4, int acc) {
    return STRIX_HIP_SUDOT4(true, a_s8x4, false, static_cast<int>(q_u8x4), acc, false);
}

// Exact int32 dot product of 32 unsigned nibbles (4 packed uint32 words) with 32 signed int8 activations (8 int32 words).
__device__ __forceinline__ int dot_subgroup(const SubGroup& sg, const int* a8_words) {
    unsigned q0, q1;
    int r = 0;
    unpack_word_u8x4(sg.w0, q0, q1);
    r = dot_u8x4(a8_words[0], q0, r);
    r = dot_u8x4(a8_words[1], q1, r);
    unpack_word_u8x4(sg.w1, q0, q1);
    r = dot_u8x4(a8_words[2], q0, r);
    r = dot_u8x4(a8_words[3], q1, r);
    unpack_word_u8x4(sg.w2, q0, q1);
    r = dot_u8x4(a8_words[4], q0, r);
    r = dot_u8x4(a8_words[5], q1, r);
    unpack_word_u8x4(sg.w3, q0, q1);
    r = dot_u8x4(a8_words[6], q0, r);
    r = dot_u8x4(a8_words[7], q1, r);
    return r;
}

// Evaluates scale * ((t_0 + t_1) + (t_2 + t_3)) across a 4-lane quad (sub = lane & 3U).
// Lane sub == 0 of each quad receives the exact parenthesized expression ((t_0 + t_1) + (t_2 + t_3)) * scale.
__device__ __forceinline__ float group_term_quad(const SubGroup& sg, const int* a8_words, int sum_a, float delta) {
    const int r = dot_subgroup(sg, a8_words);
    const int diff = r - 8 * sum_a;
    float t = delta * static_cast<float>(diff);
    t = t + strix::hip_wave32_dpp::xor32(t, 1);
    t = t + strix::hip_wave32_dpp::xor32(t, 2);
    return sg.scale * t;
}

}  // namespace strix::moe_core::int4_g128_a8
