#pragma once

#include "strix/core/profile_name.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>

namespace strix::lowprec::w6 {

inline constexpr std::string_view kProjectionIdentity = "draft-q6p32-bf16-wmma@1";
inline constexpr std::string_view kSelectorIdentity = "draft-selector-q6p32-bf16-wmma@1";
inline constexpr unsigned kMaxRows = 64U;
inline constexpr unsigned kTileOutputs = 16U;
inline constexpr weight::FormatId kTiledStorage{"resident.q6p32-n16", 1};
// TURBO register-B K64 decode kernel on the tiled image (core/lowprec_hip/q6p32_register_b.hpp).
inline constexpr std::string_view kRegisterBIdentity = "q6p32-hip-register-b-k64@1";

struct Options {
    bool layers = false;
    bool selector = false;
    bool tiled_selector = false;
};

[[nodiscard]] constexpr Options resolve(profile::Name tier, bool layers, bool selector,
                                        bool tiled_selector = false) noexcept {
    const bool enabled = tier == profile::Name::fast || tier == profile::Name::turbo;
    return {enabled && layers, enabled && selector, enabled && selector && tiled_selector};
}

[[nodiscard]] constexpr bool supports_wmma(DeviceCaps caps, bool compatible_layout) noexcept {
    return compatible_layout && caps.family == InstructionFamily::rdna_wmma && caps.supports(MatrixClass::bf16);
}

[[nodiscard]] constexpr bool rows_admitted(unsigned rows) noexcept { return rows >= 1U && rows <= kMaxRows; }

[[nodiscard]] constexpr bool selector_admitted(unsigned rank, float softcap, bool after_correction) noexcept {
    return rank != 0U && (softcap == 0.0F || after_correction);
}

[[nodiscard]] constexpr std::size_t storage_bytes(unsigned outputs, unsigned inputs) noexcept {
    if (outputs == 0U || inputs == 0U || inputs % 32U != 0U) return 0U;
    const auto row = static_cast<std::size_t>(q6p::q6p32_bytes(1U, inputs));
    return outputs <= std::numeric_limits<std::size_t>::max() / row ? outputs * row : 0U;
}

[[nodiscard]] constexpr unsigned tiled_outputs(unsigned outputs) noexcept {
    if (outputs > std::numeric_limits<unsigned>::max() - (kTileOutputs - 1U)) return 0U;
    return (outputs + kTileOutputs - 1U) / kTileOutputs * kTileOutputs;
}

[[nodiscard]] constexpr bool matches(q6p::Tensor weights, unsigned outputs, unsigned inputs) noexcept {
    return weights.base && (weights.kind == q6p::Kind::q6p32 || weights.kind == q6p::Kind::q6p32_tiled) &&
        weights.rows == outputs && weights.cols == inputs &&
        storage_bytes(weights.kind == q6p::Kind::q6p32_tiled ? tiled_outputs(outputs) : outputs, inputs) != 0U;
}

// The vocabulary can be a prefix of a padded head. Neither layout uses
// the live output count to address a weight.
[[nodiscard]] constexpr q6p::Tensor output_prefix(q6p::Tensor weights, unsigned outputs, unsigned inputs) noexcept {
    if (outputs == 0U || outputs > weights.rows || !matches(weights, weights.rows, inputs)) return {};
    weights.rows = outputs;
    return weights;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_W6_VALUE_HD __host__ __device__ inline
#else
#define STRIX_W6_VALUE_HD inline
#endif

// N16 panels store each K32 group as [16 low planes][16 high planes][16 scales].
// The final panel is padded so every group starts at an aligned address.
STRIX_W6_VALUE_HD constexpr q6p::BlockOffsets tiled_block_offsets(
    unsigned inputs, unsigned row, unsigned block) noexcept {
    const unsigned panel = row / kTileOutputs;
    const auto stride = std::uint64_t{inputs / 32U} * 26U;
    const unsigned lane = row % kTileOutputs;
    const auto base = panel * stride * kTileOutputs + std::uint64_t{block} * 26U * kTileOutputs;
    return {base + 16U * lane, base + 16U * kTileOutputs + 8U * lane,
            base + 24U * kTileOutputs + 2U * lane};
}

// Each staging chunk starts at a panel boundary. Only the last chunk may
// end inside a panel.
[[nodiscard]] inline bool tile_rows(std::span<const std::uint8_t> source, std::span<std::uint8_t> destination,
                                    unsigned outputs, unsigned inputs) {
    const auto bytes = storage_bytes(outputs, inputs);
    const auto tiled_bytes = storage_bytes(tiled_outputs(outputs), inputs);
    if (bytes == 0U || tiled_bytes == 0U || source.size() != bytes || destination.size() != tiled_bytes) return false;
    const auto stride = q6p::q6p32_bytes(1U, inputs);
    for (unsigned first = 0U; first < outputs; first += kTileOutputs) {
        const unsigned live = std::min(outputs - first, kTileOutputs);
        if (live != kTileOutputs)
            std::memset(destination.data() + first * stride, 0, kTileOutputs * stride);
        for (unsigned block = 0U; block < inputs / 32U; ++block) {
            const auto from = q6p::block_offsets(inputs, block);
            for (unsigned lane = 0U; lane < live; ++lane) {
                const unsigned row = first + lane;
                const auto* src = source.data() + row * stride;
                const auto to = tiled_block_offsets(inputs, row, block);
                std::memcpy(destination.data() + to.qs, src + from.qs, 16U);
                std::memcpy(destination.data() + to.qh, src + from.qh, 8U);
                std::memcpy(destination.data() + to.d, src + from.d, 2U);
            }
        }
    }
    return true;
}

// A scalar reader only fetches the two code bytes that hold its element.
// The tile decoder still defines the bit fields inside those bytes.
STRIX_W6_VALUE_HD float scalar_block_value(const std::uint8_t* row, q6p::BlockOffsets offset,
                                          unsigned column) noexcept {
    const unsigned half = (column / 16U) % 2U;
    const unsigned element = column % 16U;
    const unsigned byte = element % 4U;
    const auto low = row[offset.qs + 8U * half + 4U * (element / 8U) + byte];
    const auto high = row[offset.qh + 4U * half + byte];
    const auto scale_bits = static_cast<std::uint16_t>(unsigned{row[offset.d]} | (unsigned{row[offset.d + 1U]} << 8U));
#if defined(__HIP_DEVICE_COMPILE__)
    const float scale = static_cast<float>(__builtin_bit_cast(_Float16, scale_bits));
#else
    const float scale = weight::ieee_half::decode(scale_bits);
#endif
    return weight::scalar_float::bf16_round(scale * static_cast<float>(q6p::tile_code(low, high, element - byte)));
}

STRIX_W6_VALUE_HD float scalar_value(const std::uint8_t* row, unsigned width, unsigned column) noexcept {
    return scalar_block_value(row, q6p::block_offsets(width, column / 32U), column);
}

STRIX_W6_VALUE_HD float tiled_scalar_value(const std::uint8_t* base, unsigned width, unsigned row,
                                          unsigned column) noexcept {
    return scalar_block_value(base, tiled_block_offsets(width, row, column / 32U), column);
}

#undef STRIX_W6_VALUE_HD

}  // namespace strix::lowprec::w6
