#pragma once
// Shared symmetric INT4 group-128 (compressed-tensors pack-quantized) codec and resident row-block format.
//
// Wire representation (compressed-tensors pack-quantized, num_bits=4, type="int", strategy="group", group_size=128,
// symmetric=true):
//   - codes:  I32 [..., rows, cols / 8], little-endian nibble order: 8 unsigned 4-bit nibbles per 32-bit word,
//             nibble j at bit offset 4 * j, signed quantized value q = int(nibble) - 8 in [-8, +7].
//   - scales: BF16 / F16 / F32 [..., rows, cols / 128], one dequant multiplier per 128 consecutive columns.
//   - dequantised value: w[r, c] = static_cast<float>(q[r, c]) * scale[r, c / 128].
//
// Native resident row-block image (`Int4G128RowBlock`, 68 bytes per 128 weights, 4-byte aligned):
//   bytes [0, 4):   little-endian FP32 group scale (widened once from BF16 / F16 / F32 with zero precision loss)
//   bytes [4, 68):  16 little-endian uint32_t packed nibble words (identical bit layout to wire I32 codes)
// Every 16-weight chunk load (src/core/weight_decode.hpp Format::int4_g128) stays within one 128-element group and
// performs 4-byte aligned reads. Because the scale is stored in FP32, conversion from wire BF16/F16/F32 is
// unconditionally bit-exact for all finite scales (unlike FP16-only targets when BF16 scales fall outside FP16 normal
// range).
//
// Optional lossless Q4_0 conversion is also provided for callers targeting GGML Q4_0 kernels: each 128-weight group
// splits into 4 consecutive 32-weight Q4_0 blocks (18 bytes each: FP16 d + 16 nibble bytes with elements 0..15 in low
// nibbles and 16..31 in high nibbles, signed value = nibble - 8), succeeding only when every group's scale round-trips
// identically through IEEE binary16.
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_INT4_G128_HD __host__ __device__ inline
#else
#define STRIX_INT4_G128_HD inline
#endif

namespace strix::weight::int4_g128 {

inline constexpr std::uint32_t kGroupSize = 128U;
inline constexpr std::uint32_t kPackFactor = 8U;
inline constexpr std::uint32_t kWordsPerGroup = kGroupSize / kPackFactor;  // 16 uint32 words = 64 bytes
inline constexpr std::uint32_t kCodeBytesPerGroup = kWordsPerGroup * 4U;   // 64 bytes
inline constexpr std::uint32_t kRowBlockBytes = 4U + kCodeBytesPerGroup;   // 68 bytes (FP32 scale + 64B nibbles)
inline constexpr int kZeroPoint = 8;
inline constexpr int kQMin = -8;
inline constexpr int kQMax = 7;

inline constexpr std::uint32_t kQ4_0GroupSize = 32U;
inline constexpr std::uint32_t kQ4_0BlocksPerGroup = kGroupSize / kQ4_0GroupSize;  // 4
inline constexpr std::uint32_t kQ4_0BlockBytes = 18U;                              // 2B FP16 scale + 16B nibbles

enum class ScaleDtype : std::uint8_t {
    none = 0,
    f32,
    bf16,
    f16,
};

STRIX_INT4_G128_HD constexpr std::size_t scale_dtype_bytes(ScaleDtype dtype) noexcept {
    switch (dtype) {
    case ScaleDtype::f32: return 4U;
    case ScaleDtype::bf16:
    case ScaleDtype::f16: return 2U;
    default: return 0U;
    }
}

STRIX_INT4_G128_HD constexpr std::size_t row_block_bytes(std::size_t columns) noexcept {
    return (columns / kGroupSize) * kRowBlockBytes;
}

STRIX_INT4_G128_HD constexpr std::size_t q4_0_row_bytes(std::size_t columns) noexcept {
    return (columns / kQ4_0GroupSize) * kQ4_0BlockBytes;
}

STRIX_INT4_G128_HD std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8U));
}

STRIX_INT4_G128_HD std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8U) |
           (std::uint32_t{p[2]} << 16U) | (std::uint32_t{p[3]} << 24U);
}

STRIX_INT4_G128_HD void write_u16_le(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>(v >> 8U);
}

STRIX_INT4_G128_HD void write_u32_le(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

// Exact widening of a single scale element from BF16, F16, or F32 bytes (little-endian).
STRIX_INT4_G128_HD float decode_scale(const std::uint8_t* p, ScaleDtype dtype) noexcept {
    switch (dtype) {
    case ScaleDtype::f32: return scalar_float::u2f(read_u32_le(p));
    case ScaleDtype::bf16: return scalar_float::u2f(std::uint32_t{read_u16_le(p)} << 16U);
    case ScaleDtype::f16: return ieee_half::decode(read_u16_le(p));
    default: return 0.0F;
    }
}

STRIX_INT4_G128_HD bool is_finite_f32(float x) noexcept {
    return (scalar_float::f2u(x) & 0x7F800000U) != 0x7F800000U;
}

// Extracts signed quantized code in [-8, +7] at lane (0..7) of a compressed-tensors packed int32 word.
STRIX_INT4_G128_HD int decode_nibble(std::uint32_t word, unsigned lane) noexcept {
    return static_cast<int>((word >> (4U * (lane & 7U))) & 0xFU) - kZeroPoint;
}

// Packs 8 signed quantized values in [-8, +7] into one compressed-tensors uint32 word (offset-8 nibbles).
STRIX_INT4_G128_HD std::uint32_t pack_8_signed(const int (&q)[8]) noexcept {
    std::uint32_t word = 0U;
    for (unsigned j = 0; j < 8U; ++j) {
        const int clamped = q[j] < kQMin ? kQMin : (q[j] > kQMax ? kQMax : q[j]);
        word |= static_cast<std::uint32_t>(clamped + kZeroPoint) << (4U * j);
    }
    return word;
}

// Extracts one dequantised element from a native 68-byte/group row-block image.
STRIX_INT4_G128_HD float decode_row_block_element(const std::uint8_t* row, std::size_t col) noexcept {
    const std::size_t group = col / kGroupSize;
    const std::size_t local = col % kGroupSize;
    const std::uint8_t* block = row + group * kRowBlockBytes;
    const float scale = scalar_float::u2f(read_u32_le(block));
    const std::uint32_t word = read_u32_le(block + 4U + (local / kPackFactor) * 4U);
    return static_cast<float>(decode_nibble(word, static_cast<unsigned>(local % kPackFactor))) * scale;
}

// Packs one row of compressed-tensors INT4 g128 wire bytes (little-endian I32 words + BF16/F16/F32 scales) into the
// native 68-byte/group row-block image. Returns false on shape mismatch or non-finite scale.
inline bool pack_row_blocks_from_wire(std::span<const std::uint8_t> packed_bytes,
                                      std::span<const std::uint8_t> scale_bytes,
                                      ScaleDtype scale_dtype,
                                      std::size_t columns,
                                      std::span<std::uint8_t> out) noexcept {
    const std::size_t s_elem = scale_dtype_bytes(scale_dtype);
    if (columns == 0U || columns % kGroupSize != 0U || s_elem == 0U) return false;
    const std::size_t groups = columns / kGroupSize;
    if (packed_bytes.size() != groups * kCodeBytesPerGroup ||
        scale_bytes.size() != groups * s_elem ||
        out.size() != groups * kRowBlockBytes) {
        return false;
    }
    for (std::size_t g = 0; g < groups; ++g) {
        const float s = decode_scale(scale_bytes.data() + g * s_elem, scale_dtype);
        if (!is_finite_f32(s)) return false;
        std::uint8_t* dst = out.data() + g * kRowBlockBytes;
        write_u32_le(dst, scalar_float::f2u(s));
        std::memcpy(dst + 4U, packed_bytes.data() + g * kCodeBytesPerGroup, kCodeBytesPerGroup);
    }
    return true;
}

// Decodes one row from native 68-byte/group row-block image into FP32 weights.
inline bool decode_row_blocks(std::span<const std::uint8_t> row_blocks,
                              std::size_t columns,
                              std::span<float> out) noexcept {
    if (columns == 0U || columns % kGroupSize != 0U || out.size() != columns) return false;
    const std::size_t groups = columns / kGroupSize;
    if (row_blocks.size() != groups * kRowBlockBytes) return false;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* block = row_blocks.data() + g * kRowBlockBytes;
        const float s = scalar_float::u2f(read_u32_le(block));
        if (!is_finite_f32(s)) return false;
        for (std::size_t w = 0; w < kWordsPerGroup; ++w) {
            const std::uint32_t word = read_u32_le(block + 4U + w * 4U);
            const std::size_t base = g * kGroupSize + w * kPackFactor;
            for (unsigned j = 0; j < kPackFactor; ++j) {
                out[base + j] = static_cast<float>(decode_nibble(word, j)) * s;
            }
        }
    }
    return true;
}

// Unpacks one row directly from wire little-endian I32 packed bytes + BF16/F16/F32 scale bytes into FP32.
// Rejects non-finite scales so malformed checkpoints never propagate NaN/Inf weights silently.
inline bool unpack_wire_row(std::span<const std::uint8_t> packed_bytes,
                            std::span<const std::uint8_t> scale_bytes,
                            ScaleDtype scale_dtype,
                            std::size_t columns,
                            std::span<float> out) noexcept {
    const std::size_t s_elem = scale_dtype_bytes(scale_dtype);
    if (columns == 0U || columns % kGroupSize != 0U || s_elem == 0U || out.size() != columns) return false;
    const std::size_t groups = columns / kGroupSize;
    if (packed_bytes.size() != groups * kCodeBytesPerGroup || scale_bytes.size() != groups * s_elem) return false;
    for (std::size_t g = 0; g < groups; ++g) {
        const float s = decode_scale(scale_bytes.data() + g * s_elem, scale_dtype);
        if (!is_finite_f32(s)) return false;
        const std::uint8_t* gptr = packed_bytes.data() + g * kCodeBytesPerGroup;
        for (std::size_t w = 0; w < kWordsPerGroup; ++w) {
            const std::uint32_t word = read_u32_le(gptr + w * 4U);
            const std::size_t base = g * kGroupSize + w * kPackFactor;
            for (unsigned j = 0; j < kPackFactor; ++j) {
                out[base + j] = static_cast<float>(decode_nibble(word, j)) * s;
            }
        }
    }
    return true;
}

// Returns true iff `s` is finite and widens bit-identically after IEEE binary16 round-trip.
STRIX_INT4_G128_HD bool scale_fits_f16_exact(float s, std::uint16_t& f16_bits) noexcept {
    if (!is_finite_f32(s)) return false;
    if (!ieee_half::encode_finite(s, f16_bits)) return false;
    return scalar_float::f2u(ieee_half::decode(f16_bits)) == scalar_float::f2u(s);
}

// Checks whether every scale in a wire scale plane converts losslessly to IEEE binary16 (Q4_0 requirement).
inline bool scales_fit_f16_exact(std::span<const std::uint8_t> scale_bytes, ScaleDtype scale_dtype) noexcept {
    const std::size_t s_elem = scale_dtype_bytes(scale_dtype);
    if (s_elem == 0U || scale_bytes.empty() || scale_bytes.size() % s_elem != 0U) return false;
    const std::size_t count = scale_bytes.size() / s_elem;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits = 0U;
        if (!scale_fits_f16_exact(decode_scale(scale_bytes.data() + i * s_elem, scale_dtype), bits)) return false;
    }
    return true;
}

// Losslessly converts one wire INT4 g128 row to GGML Q4_0 blocks (4 x 32-element blocks per 128-element group).
// Returns false if dimensions disagree or if any group scale does not round-trip bit-identically through FP16.
inline bool convert_wire_row_to_q4_0_exact(std::span<const std::uint8_t> packed_bytes,
                                           std::span<const std::uint8_t> scale_bytes,
                                           ScaleDtype scale_dtype,
                                           std::size_t columns,
                                           std::span<std::uint8_t> q4_0_out) noexcept {
    const std::size_t s_elem = scale_dtype_bytes(scale_dtype);
    if (columns == 0U || columns % kGroupSize != 0U || s_elem == 0U) return false;
    const std::size_t groups = columns / kGroupSize;
    if (packed_bytes.size() != groups * kCodeBytesPerGroup ||
        scale_bytes.size() != groups * s_elem ||
        q4_0_out.size() != q4_0_row_bytes(columns)) {
        return false;
    }
    for (std::size_t g = 0; g < groups; ++g) {
        std::uint16_t d_f16 = 0U;
        const float s = decode_scale(scale_bytes.data() + g * s_elem, scale_dtype);
        if (!scale_fits_f16_exact(s, d_f16)) return false;
        const std::uint8_t* gptr = packed_bytes.data() + g * kCodeBytesPerGroup;
        // Extract all 128 raw unsigned offset-8 nibbles for this group.
        std::uint8_t nibbles[kGroupSize];
        for (std::size_t w = 0; w < kWordsPerGroup; ++w) {
            const std::uint32_t word = read_u32_le(gptr + w * 4U);
            for (unsigned j = 0; j < kPackFactor; ++j) {
                nibbles[w * kPackFactor + j] = static_cast<std::uint8_t>((word >> (4U * j)) & 0xFU);
            }
        }
        // Emit 4 consecutive 32-element GGML Q4_0 blocks: low nibble = j, high nibble = j + 16.
        for (std::size_t b = 0; b < kQ4_0BlocksPerGroup; ++b) {
            std::uint8_t* dst = q4_0_out.data() + (g * kQ4_0BlocksPerGroup + b) * kQ4_0BlockBytes;
            write_u16_le(dst, d_f16);
            const std::uint8_t* sub = nibbles + b * kQ4_0GroupSize;
            for (std::size_t j = 0; j < 16U; ++j) {
                dst[2U + j] = static_cast<std::uint8_t>((sub[j] & 0xFU) | ((sub[j + 16U] & 0xFU) << 4U));
            }
        }
    }
    return true;
}

}  // namespace strix::weight::int4_g128

#undef STRIX_INT4_G128_HD
