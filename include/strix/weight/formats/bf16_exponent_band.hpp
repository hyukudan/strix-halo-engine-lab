#pragma once
// Lossless exponent-banded BF16 rows ("band128"): the same BF16 bits in ~12.3 bits per weight.
//
// Trained BF16 weights keep the exponents of 32 neighbouring weights within a narrow band (measured on the dense BF16
// tensors of two checkpoints: 99.8 % of 32-blocks span at most 15 binades). A 32-block therefore stores its smallest
// exponent once and every weight as {sign, 7 mantissa bits} plus a 4-bit exponent offset. Decoding is shift, mask and
// add per weight (no serial chain) and rebuilds the original BF16 halfword, so a dot product over the decoded values is
// bit-identical to the one over the BF16 row (EXACT tier).
//
// Row layout (K a multiple of 128; every field 4-byte aligned when the row pitch and image base are):
//   superblock s (128 weights, 196 bytes) at row + 196 * s:
//     [0, 4)     base exponent of each 32-block (kEscape: the block lives in the escape table)
//     [4, 132)   one byte per weight: sign << 7 | mantissa (7 bits)
//     [132, 196) 4-bit offsets, 16 bytes per 32-block; word w of a block holds weights 8w..8w+7: byte b of the word keeps
//                weight 8w+b in its low nibble and weight 8w+4+b in its high nibble (two masks expand a word to bytes)
//   An escape block (exponent span > 15, or an Inf/NaN-only base) keeps its sign/mantissa bytes in place; the first 4
//   bytes of its offset field hold the byte distance from the row start to 32 raw exponent bytes in the escape table,
//   which follows the last row of the image (one table per matrix, entries 32 bytes, 4-byte aligned).
// Image: rows * pitch bytes (pitch = row_bytes(K)), then escapes * 32 bytes.

#include "strix/weight/formats/ieee_half.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace strix::weight::bf16_band {

inline constexpr unsigned kSuperWeights = 128U;
inline constexpr unsigned kBlockWeights = 32U;
inline constexpr unsigned kSuperBytes = 196U;
inline constexpr unsigned kSignMantissaOffset = 4U;
inline constexpr unsigned kOffsetsOffset = 132U;
inline constexpr unsigned kOffsetBytesPerBlock = 16U;
inline constexpr unsigned kEscapeBytes = 32U;
inline constexpr unsigned kMaxOffset = 15U;
inline constexpr std::uint8_t kEscape = 0xFFU;

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr std::size_t row_bytes(std::size_t inputs) noexcept {
    return inputs / kSuperWeights * kSuperBytes;
}

[[nodiscard]] inline constexpr unsigned exponent_of(std::uint16_t bits) noexcept { return (bits >> 7U) & 0xFFU; }

// Base exponent of one 32-block, or kEscape when the block cannot be banded.
[[nodiscard]] inline std::uint8_t block_base(const std::uint16_t* block) noexcept {
    unsigned lo = 255U, hi = 0U;
    for (unsigned e = 0; e < kBlockWeights; ++e) {
        const unsigned x = exponent_of(block[e]);
        lo = x < lo ? x : lo;
        hi = x > hi ? x : hi;
    }
    return hi - lo > kMaxOffset || lo == kEscape ? kEscape : static_cast<std::uint8_t>(lo);
}

struct Plan {
    std::size_t rows = 0, inputs = 0, pitch = 0, escapes = 0;
    [[nodiscard]] std::size_t bytes() const noexcept { return rows * pitch + escapes * kEscapeBytes; }
    [[nodiscard]] double bits_per_weight() const noexcept {
        return rows * inputs == 0 ? 0.0 : double(bytes()) * 8.0 / double(rows * inputs);
    }
};

// The image geometry of a rows x inputs BF16 matrix (row-major halfwords). valid == false: K not a multiple of 128, a
// size overflow, or an escape distance past 32 bits (the matrix stays plain BF16).
struct PlanResult {
    Plan plan;
    bool valid = false;
};
[[nodiscard]] inline PlanResult plan(std::span<const std::uint16_t> bf16, std::size_t rows, std::size_t inputs) {
    PlanResult r{};
    if (rows == 0U || inputs == 0U || inputs % kSuperWeights != 0U || bf16.size() / inputs < rows ||
        bf16.size() != rows * inputs)
        return r;
    r.plan = {rows, inputs, row_bytes(inputs), 0U};
    if (rows > std::numeric_limits<std::size_t>::max() / r.plan.pitch) return r;
    for (std::size_t b = 0; b < bf16.size() / kBlockWeights; ++b)
        r.plan.escapes += block_base(bf16.data() + b * kBlockWeights) == kEscape;
    const auto bytes = r.plan.bytes();
    r.valid = bytes - kEscapeBytes < std::numeric_limits<std::uint32_t>::max() || r.plan.escapes == 0U;
    return r;
}

// Pack into image (size == plan.bytes()). false: the plan does not describe this matrix / image.
[[nodiscard]] inline bool pack(std::span<const std::uint16_t> bf16, const Plan& p, std::span<std::uint8_t> image) {
    if (p.inputs == 0U || p.inputs % kSuperWeights != 0U || p.pitch != row_bytes(p.inputs) ||
        bf16.size() != p.rows * p.inputs || image.size() != p.bytes())
        return false;
    std::memset(image.data(), 0, image.size());
    std::size_t escape = 0;
    const std::size_t table = p.rows * p.pitch;
    for (std::size_t r = 0; r < p.rows; ++r) {
        std::uint8_t* row = image.data() + r * p.pitch;
        for (std::size_t s = 0; s < p.inputs / kSuperWeights; ++s) {
            std::uint8_t* super = row + s * kSuperBytes;
            for (unsigned b = 0; b < kSuperWeights / kBlockWeights; ++b) {
                const std::uint16_t* w = bf16.data() + r * p.inputs + s * kSuperWeights + b * kBlockWeights;
                const std::uint8_t base = block_base(w);
                super[b] = base;
                std::uint8_t* offsets = super + kOffsetsOffset + b * kOffsetBytesPerBlock;
                for (unsigned e = 0; e < kBlockWeights; ++e)
                    super[kSignMantissaOffset + b * kBlockWeights + e] =
                        static_cast<std::uint8_t>(((w[e] >> 8U) & 0x80U) | (w[e] & 0x7FU));
                if (base == kEscape) {
                    if (escape == p.escapes) return false;
                    const std::size_t at = table + escape * kEscapeBytes;
                    const std::size_t distance = at - r * p.pitch;
                    if (distance > std::numeric_limits<std::uint32_t>::max()) return false;
                    const auto d32 = static_cast<std::uint32_t>(distance);
                    std::memcpy(offsets, &d32, sizeof(d32));
                    for (unsigned e = 0; e < kBlockWeights; ++e)
                        image[at + e] = static_cast<std::uint8_t>(exponent_of(w[e]));
                    ++escape;
                    continue;
                }
                for (unsigned e = 0; e < kBlockWeights; ++e) {
                    const unsigned word = e / 8U, lane = e % 8U;
                    const unsigned off = exponent_of(w[e]) - base;
                    offsets[word * 4U + lane % 4U] |= static_cast<std::uint8_t>(off << (lane < 4U ? 0U : 4U));
                }
            }
        }
    }
    return escape == p.escapes;
}

// Register decode of one weight (column i of the row that starts at `row`): the original BF16 halfword.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline std::uint16_t decode(const std::uint8_t* row, std::size_t i) noexcept {
    const std::uint8_t* super = row + i / kSuperWeights * kSuperBytes;
    const unsigned j = static_cast<unsigned>(i % kSuperWeights), b = j / kBlockWeights, e = j % kBlockWeights;
    const unsigned sm = super[kSignMantissaOffset + j];
    unsigned exponent;
    if (super[b] == kEscape) {
        std::uint32_t distance;
        const auto* p = super + kOffsetsOffset + b * kOffsetBytesPerBlock;
        distance = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
        exponent = row[distance + e];
    } else {
        const unsigned word = e / 8U, lane = e % 8U;
        const unsigned byte = super[kOffsetsOffset + b * kOffsetBytesPerBlock + word * 4U + lane % 4U];
        exponent = super[b] + ((byte >> (lane < 4U ? 0U : 4U)) & 15U);
    }
    return static_cast<std::uint16_t>(((sm & 0x80U) << 8U) | (exponent << 7U) | (sm & 0x7FU));
}

// Convenience: plan + pack into a new vector (empty: the matrix stays plain BF16).
struct Image {
    Plan plan;
    std::vector<std::uint8_t> bytes;
};
[[nodiscard]] inline Image pack_matrix(std::span<const std::uint16_t> bf16, std::size_t rows, std::size_t inputs) {
    Image out{};
    const auto planned = plan(bf16, rows, inputs);
    if (!planned.valid) return out;
    out.plan = planned.plan;
    out.bytes.resize(out.plan.bytes());
    if (!pack(bf16, out.plan, out.bytes)) out = {};
    return out;
}

// Exact admission only. A single nonzero discarded bit rejects the whole
// matrix, including NaN payloads, signed subnormals and outliers.
inline Image pack_expanded(std::span<const float> data, std::size_t rows, std::size_t width) {
    std::vector<std::uint16_t> bits(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto word = std::bit_cast<std::uint32_t>(data[i]);
        if (word & 65535U) return {};
        bits[i] = static_cast<std::uint16_t>(word >> 16);
    }
    auto image = pack_matrix(bits, rows, width);
    if (image.bytes.size() >= data.size_bytes()) return {};
    return image;
}

// Exact intersection of finite IEEE half and BF16. Preserve signed zero,
// admit subnormals only when exactly representable and keep special values raw.
inline Image pack_half(std::span<const std::uint16_t> half, std::size_t rows, std::size_t width) {
    std::vector<std::uint16_t> bits(half.size());
    for (std::size_t i = 0; i < half.size(); ++i) {
        if ((half[i] & 0x7c00U) == 0x7c00U) return {};
        const auto word = std::bit_cast<std::uint32_t>(ieee_half::decode(half[i]));
        if (word & 65535U) return {};
        bits[i] = static_cast<std::uint16_t>(word >> 16);
    }
    auto image = pack_matrix(bits, rows, width);
    if (image.bytes.size() >= half.size_bytes()) return {};
    return image;
}

}  // namespace strix::weight::bf16_band
