#pragma once

// Lossless 4-bit KV group pack/unpack helpers reusing strix::weight::FractionalKV.
//
// Group layout (32 elements -> 20 bytes, 3.2x smaller than 64 bytes FP16):
//   - packed[0..15]: 16 bytes of 4-bit unsigned codes (0..15)
//                    low nibble  = element 2*b     (bits 0..3)
//                    high nibble = element 2*b + 1 (bits 4..7)
//   - scale:         uint16_t IEEE binary16 bits
//   - offset:        uint16_t IEEE binary16 bits
//
// Quantization matches both FractionalKV::encode/decode (host reference) and
// strix::exec::dense_step::fractional_round (CUDA/HIP device path) bit for bit
// for all finite inputs under the default round-to-nearest-even mode.

#include "strix/numeric/f16_bits.hpp"
#include "strix/weight/formats/fractional_q4.hpp"
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_FRAC_Q4_PACK_HD __host__ __device__
#else
#define STRIX_FRAC_Q4_PACK_HD
#endif

namespace strix::weight {

inline constexpr std::size_t kFractionalQ4GroupSize = 32;
inline constexpr std::size_t kFractionalQ4PackedBytes = sizeof(FractionalKV);
inline constexpr std::size_t kFractionalQ4Fp16Bytes = kFractionalQ4GroupSize * sizeof(std::uint16_t);

static_assert(kFractionalQ4PackedBytes == 20, "FractionalKV must be exactly 20 bytes per 32-element group");
static_assert(kFractionalQ4Fp16Bytes == 64, "FP16-expanded group must be 64 bytes");
static_assert(offsetof(FractionalKV, packed) == 0, "packed nibbles must start at offset 0");
static_assert(offsetof(FractionalKV, scale) == 16, "FP16 scale must sit at offset 16");
static_assert(offsetof(FractionalKV, offset) == 18, "FP16 offset must sit at offset 18");

STRIX_FRAC_Q4_PACK_HD inline float fractional_q4_nearbyint(float x) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return nearbyintf(x);
#else
    return std::nearbyint(x);
#endif
}

STRIX_FRAC_Q4_PACK_HD inline std::uint8_t fractional_q4_clamp_code(float q) {
    if (q <= 0.F) return 0U;
    if (q >= 15.F) return 15U;
    return static_cast<std::uint8_t>(q);
}

STRIX_FRAC_Q4_PACK_HD inline std::uint8_t* fractional_q4_packed_ptr(FractionalKV& group) {
    return reinterpret_cast<std::uint8_t*>(&group.packed);
}

STRIX_FRAC_Q4_PACK_HD inline const std::uint8_t* fractional_q4_packed_ptr(const FractionalKV& group) {
    return reinterpret_cast<const std::uint8_t*>(&group.packed);
}

STRIX_FRAC_Q4_PACK_HD inline void pack_q4_codes(const std::uint8_t codes[kFractionalQ4GroupSize],
                                                std::uint16_t scale_bits,
                                                std::uint16_t offset_bits,
                                                FractionalKV& out) {
    std::uint8_t* dst = fractional_q4_packed_ptr(out);
    for (std::size_t b = 0; b < 16; ++b) {
        const std::uint8_t lo = static_cast<std::uint8_t>(codes[2 * b] & 0x0FU);
        const std::uint8_t hi = static_cast<std::uint8_t>(codes[2 * b + 1] & 0x0FU);
        dst[b] = static_cast<std::uint8_t>(lo | static_cast<std::uint8_t>(hi << 4U));
    }
    out.scale = scale_bits;
    out.offset = offset_bits;
}

STRIX_FRAC_Q4_PACK_HD inline std::uint8_t unpack_q4_code(const FractionalKV& group, unsigned i) {
    const std::uint8_t* src = fractional_q4_packed_ptr(group);
    return static_cast<std::uint8_t>((src[i >> 1U] >> (4U * (i & 1U))) & 0x0FU);
}

STRIX_FRAC_Q4_PACK_HD inline void unpack_q4_group(const FractionalKV& group,
                                                  std::uint8_t codes[kFractionalQ4GroupSize]) {
    const std::uint8_t* src = fractional_q4_packed_ptr(group);
    for (std::size_t b = 0; b < 16; ++b) {
        const std::uint8_t byte = src[b];
        codes[2 * b] = static_cast<std::uint8_t>(byte & 0x0FU);
        codes[2 * b + 1] = static_cast<std::uint8_t>((byte >> 4U) & 0x0FU);
    }
}

STRIX_FRAC_Q4_PACK_HD inline void pack_q4_group(const float src[kFractionalQ4GroupSize],
                                                FractionalKV& out) {
    using namespace numeric::f16_bits;
    float lo = src[0];
    float hi = src[0];
    for (std::size_t i = 1; i < kFractionalQ4GroupSize; ++i) {
        const float v = src[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const float span = hi > lo ? (hi - lo) : (hi < 0.F ? -hi : hi);
    const float raw_scale = span / 15.F;
    out.scale = f32_to_f16_bits(raw_scale > 0x1p-24F ? raw_scale : 0x1p-24F);
    const float s = f16_bits_to_f32(out.scale);
    out.offset = f32_to_f16_bits(lo / s);
    const float o = f16_bits_to_f32(out.offset);
    std::uint8_t* dst = fractional_q4_packed_ptr(out);
    for (std::size_t b = 0; b < 16; ++b) {
        const std::uint8_t c0 = fractional_q4_clamp_code(fractional_q4_nearbyint(src[2 * b] / s - o));
        const std::uint8_t c1 = fractional_q4_clamp_code(fractional_q4_nearbyint(src[2 * b + 1] / s - o));
        dst[b] = static_cast<std::uint8_t>(c0 | static_cast<std::uint8_t>(c1 << 4U));
    }
}

STRIX_FRAC_Q4_PACK_HD inline FractionalKV pack_q4_group(const float src[kFractionalQ4GroupSize]) {
    FractionalKV out{};
    pack_q4_group(src, out);
    return out;
}

STRIX_FRAC_Q4_PACK_HD inline void dequant_q4_group(const FractionalKV& group,
                                                   float dst[kFractionalQ4GroupSize]) {
    using namespace numeric::f16_bits;
    const float s = f16_bits_to_f32(group.scale);
    const float o = f16_bits_to_f32(group.offset);
    const std::uint8_t* src = fractional_q4_packed_ptr(group);
    for (std::size_t b = 0; b < 16; ++b) {
        const std::uint8_t byte = src[b];
        dst[2 * b] = (static_cast<float>(byte & 0x0FU) + o) * s;
        dst[2 * b + 1] = (static_cast<float>((byte >> 4U) & 0x0FU) + o) * s;
    }
}

STRIX_FRAC_Q4_PACK_HD inline void dequant_q4_group_f16_bits(const FractionalKV& group,
                                                            std::uint16_t dst[kFractionalQ4GroupSize]) {
    using namespace numeric::f16_bits;
    const float s = f16_bits_to_f32(group.scale);
    const float o = f16_bits_to_f32(group.offset);
    const std::uint8_t* src = fractional_q4_packed_ptr(group);
    for (std::size_t b = 0; b < 16; ++b) {
        const std::uint8_t byte = src[b];
        dst[2 * b] = f32_to_f16_bits((static_cast<float>(byte & 0x0FU) + o) * s);
        dst[2 * b + 1] = f32_to_f16_bits((static_cast<float>((byte >> 4U) & 0x0FU) + o) * s);
    }
}

STRIX_FRAC_Q4_PACK_HD inline void pack_q4_row(const float* src,
                                              FractionalKV* dst,
                                              std::size_t num_groups) {
    for (std::size_t g = 0; g < num_groups; ++g) {
        pack_q4_group(src + g * kFractionalQ4GroupSize, dst[g]);
    }
}

STRIX_FRAC_Q4_PACK_HD inline void dequant_q4_row(const FractionalKV* src,
                                                 float* dst,
                                                 std::size_t num_groups) {
    for (std::size_t g = 0; g < num_groups; ++g) {
        dequant_q4_group(src[g], dst + g * kFractionalQ4GroupSize);
    }
}

STRIX_FRAC_Q4_PACK_HD inline void dequant_q4_row_f16_bits(const FractionalKV* src,
                                                          std::uint16_t* dst,
                                                          std::size_t num_groups) {
    for (std::size_t g = 0; g < num_groups; ++g) {
        dequant_q4_group_f16_bits(src[g], dst + g * kFractionalQ4GroupSize);
    }
}

constexpr std::size_t fractional_q4_packed_bytes(std::size_t elements) {
    return (elements / kFractionalQ4GroupSize) * kFractionalQ4PackedBytes;
}

constexpr std::size_t fractional_q4_fp16_bytes(std::size_t elements) {
    return elements * sizeof(std::uint16_t);
}

}  // namespace strix::weight

#undef STRIX_FRAC_Q4_PACK_HD
