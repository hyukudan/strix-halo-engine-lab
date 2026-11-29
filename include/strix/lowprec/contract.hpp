#pragma once

#include "strix/lowprec/format.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::lowprec {

enum class Accumulate : std::uint8_t { fp32, i32, i32_then_fp32 };
// Conversion of operands formed by the operation. A FP16/BF16 output store
// always rounds to nearest even.
enum class Rounding : std::uint8_t { none, nearest_even, nearest_even_saturate, toward_zero };

// Matrix B is stored as N rows of K values. The operation computes A * B^T.
// For i32_then_fp32, reduce a signed integer dot between successive boundaries
// of either input scale, then fold in ascending order with
// fma(float(dot), scale_a * scale_b, sum). Q4K_A8 uses its affine group fold.
// The candidate identity names any specialized operation order and casts.
struct GemmQContract {
    Operand a{};
    Operand b{};
    Accumulate accumulate = Accumulate::fp32;
    Rounding rounding = Rounding::none;
    Format output = Format::fp32;

    constexpr bool operator==(const GemmQContract&) const noexcept = default;
};

// Reads the visible K and V cache and returns the softmax-weighted V.
// Q describes the input storage before any internal quantization.
struct KvQReadContract {
    Operand q{};
    Operand k{};
    Operand v{};
    Accumulate accumulate = Accumulate::fp32;
    Rounding rounding = Rounding::none;
    Format output = Format::fp32;

    constexpr bool operator==(const KvQReadContract&) const noexcept = default;
};

// Addresses are in the selected body's memory space. Row and plane strides
// are in bytes. A zero row stride denotes tight packing if the binding admits
// implicit strides. A zero plane stride denotes a single plane. Tensor scales
// broadcast over the view; row scales index rows and channel scales index
// logical columns. Token-head scales index rows within their plane. NVFP4 outer
// scales are tensor-wide or per row for each separately bound tensor. For SP,
// metadata points to the encoded tensor header. A native binding may require
// its existing physical packing.
struct OperandView {
    const void* data = nullptr;
    const void* scales = nullptr;
    const float* outer_scales = nullptr;
    const void* metadata = nullptr;
    std::size_t row_stride_bytes = 0;
    std::size_t plane_stride_bytes = 0;
    std::size_t scale_row_stride_bytes = 0;
    std::size_t scale_plane_stride_bytes = 0;
    std::size_t column_stride_bytes = 0; // Zero means the format's contiguous packing.
};

struct OutputView {
    void* data = nullptr;
    std::size_t row_stride_bytes = 0;
    std::size_t plane_stride_bytes = 0;
};

struct GemmQArgs {
    OperandView a{};
    OperandView b{};
    OutputView output{};
    std::size_t m = 0, n = 0, k = 0;
};

struct KvQRowSelection {
    const std::uint32_t* map = nullptr; // Logical to physical KV rows.
    std::size_t physical_rows = 0; // Extent of each physical plane when map is present.
    const std::uint32_t* key_limits = nullptr; // Exclusive logical key limit per query row.
};

// One request. Head planes are explicit in the views. The caller supplies
// only the visible cache extent; logical positions are independent of its
// physical origin. Window zero means the full visible extent.
struct KvQReadArgs {
    OperandView q{};
    OperandView k{};
    OperandView v{};
    OutputView output{};
    std::size_t query_rows = 0, kv_rows = 0;
    std::size_t query_heads = 0, kv_heads = 0;
    std::size_t head_dim = 0, value_dim = 0;
    std::uint64_t query_position = 0, kv_position = 0, window = 0;
    float softmax_scale = 1.0F;
    bool causal = true;
    KvQRowSelection selection{};
};

namespace detail {

[[nodiscard]] constexpr bool valid_accumulate(Accumulate accumulate) noexcept {
    return accumulate == Accumulate::fp32 || accumulate == Accumulate::i32 ||
           accumulate == Accumulate::i32_then_fp32;
}

[[nodiscard]] constexpr bool valid_rounding(Rounding rounding) noexcept {
    return rounding == Rounding::none || rounding == Rounding::nearest_even ||
           rounding == Rounding::nearest_even_saturate || rounding == Rounding::toward_zero;
}

[[nodiscard]] constexpr bool exact_storage(Format format) noexcept {
    return !format_info(format).lossy;
}

[[nodiscard]] constexpr bool floating_output(Format format) noexcept {
    return exact_storage(format) && format != Format::int32;
}

[[nodiscard]] constexpr bool integer_codes(Format format) noexcept {
    return format == Format::int8 || format == Format::int4;
}

} // namespace detail

[[nodiscard]] constexpr bool valid(const GemmQContract& contract) noexcept {
    if (!valid(contract.a) || !valid(contract.b) || contract.a.format == Format::q4k_a8 ||
        !detail::valid_accumulate(contract.accumulate) || !detail::valid_rounding(contract.rounding)) return false;
    if (contract.accumulate == Accumulate::i32) {
        return detail::integer_codes(contract.a.format) && detail::integer_codes(contract.b.format) &&
               contract.rounding == Rounding::none && contract.output == Format::int32;
    }
    if (!detail::floating_output(contract.output)) return false;
    if (contract.b.format == Format::q4k_a8) {
        return contract.a == Operand{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, 32}} &&
               contract.accumulate == Accumulate::i32_then_fp32;
    }
    return contract.accumulate == Accumulate::fp32 ||
           (detail::integer_codes(contract.a.format) && detail::integer_codes(contract.b.format));
}

[[nodiscard]] constexpr bool valid(const KvQReadContract& contract) noexcept {
    return valid(contract.q) && valid(contract.k) && valid(contract.v) &&
           contract.q.format != Format::q4k_a8 && contract.k.format != Format::q4k_a8 &&
           contract.v.format != Format::q4k_a8 && contract.accumulate != Accumulate::i32 &&
           detail::valid_accumulate(contract.accumulate) && detail::valid_rounding(contract.rounding) &&
           detail::floating_output(contract.output);
}

[[nodiscard]] constexpr bool exact_storage(const GemmQContract& contract) noexcept {
    return detail::exact_storage(contract.a.format) && detail::exact_storage(contract.b.format) &&
           detail::exact_storage(contract.output);
}

[[nodiscard]] constexpr bool exact_storage(const KvQReadContract& contract) noexcept {
    return detail::exact_storage(contract.q.format) && detail::exact_storage(contract.k.format) &&
           detail::exact_storage(contract.v.format) && detail::exact_storage(contract.output);
}

namespace operand {

struct Bound {
    Operand operand{};
    OperandView view{};
};

namespace detail {

constexpr std::size_t groups(std::size_t count, std::size_t width) noexcept {
    return count / width + static_cast<unsigned>(count % width != 0U);
}

inline bool bind_bytes(const void* base, std::size_t rows, std::size_t planes, std::size_t row_bytes,
                       std::size_t& row_stride, std::size_t& plane_stride) noexcept {
    if (!base) return false;
    if (row_stride == 0U) row_stride = row_bytes;
    const auto limit = std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(base);
    if (row_stride < row_bytes || row_bytes > limit || rows - 1U > (limit - row_bytes) / row_stride) return false;
    if (planes == 1U) return true;
    const auto extent = (rows - 1U) * row_stride + row_bytes;
    return plane_stride >= extent && planes - 1U <= (limit - extent) / plane_stride;
}

} // namespace detail

// Normalize tight row strides and validate layout arithmetic. Supplied buffers
// must cover the declared extent and metadata must already be validated.
[[nodiscard]] inline bool bind(Operand operand, OperandView view, std::size_t rows, std::size_t columns,
                               Bound& result, std::size_t planes = 1) noexcept {
    if (!valid(operand) || rows == 0U || columns == 0U || planes == 0U) return false;
    const auto info = format_info(operand.format);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    std::size_t row_bytes;
    if (info.packing == Packing::scalar) {
        if (view.column_stride_bytes == 0U) view.column_stride_bytes = info.block_bytes;
        if (view.column_stride_bytes < info.block_bytes ||
            columns - 1U > (max - info.block_bytes) / view.column_stride_bytes) return false;
        row_bytes = (columns - 1U) * view.column_stride_bytes + info.block_bytes;
    } else {
        if (view.column_stride_bytes != 0U) return false;
        if (info.packing == Packing::low_nibble_first) {
            row_bytes = detail::groups(columns, 2U);
        } else {
            if (columns % info.block_elements != 0U ||
                columns / info.block_elements > max / info.block_bytes) return false;
            row_bytes = columns / info.block_elements * info.block_bytes;
        }
    }
    if (!detail::bind_bytes(view.data, rows, planes, row_bytes, view.row_stride_bytes, view.plane_stride_bytes))
        return false;

    const auto scale = operand.scales;
    using enum ScaleEncoding;
    if (scale.encoding == sp && !view.metadata) return false;
    if (scale.encoding != none && scale.encoding != sp && scale.encoding != q4k) {
        const bool broadcast = scale.granularity == ScaleGranularity::tensor ||
                               scale.granularity == ScaleGranularity::channel;
        const std::size_t count = scale.granularity == ScaleGranularity::group
                                      ? detail::groups(columns, scale.group_size)
                                      : scale.granularity == ScaleGranularity::channel ? columns : 1U;
        const std::size_t item_bytes = scale.encoding == fp32 ? 4U : scale.encoding == fp16 ? 2U : 1U;
        if (count > max / item_bytes ||
            !detail::bind_bytes(view.scales, broadcast ? 1U : rows, broadcast ? 1U : planes, count * item_bytes,
                                view.scale_row_stride_bytes, view.scale_plane_stride_bytes)) return false;
    }
    if (scale.outer != ScaleGranularity::none) {
        const auto outer_rows = scale.outer == ScaleGranularity::row ? rows : 1U;
        std::size_t row_stride = sizeof(float), plane_stride = 0;
        if (reinterpret_cast<std::uintptr_t>(view.outer_scales) % alignof(float) != 0U ||
            !detail::bind_bytes(view.outer_scales, outer_rows, 1, sizeof(float), row_stride, plane_stride)) return false;
    }
    result = {operand, view};
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_LOWPREC_HD __host__ __device__ inline
#else
#define STRIX_LOWPREC_HD inline
#endif

namespace detail {

STRIX_LOWPREC_HD const std::uint8_t* row_data(const Bound& bound, std::size_t row, std::size_t plane) noexcept {
    return static_cast<const std::uint8_t*>(bound.view.data) +
           plane * bound.view.plane_stride_bytes + row * bound.view.row_stride_bytes;
}

STRIX_LOWPREC_HD std::uint32_t load_le(const std::uint8_t* data, unsigned bytes) noexcept {
    std::uint32_t bits = 0;
    for (unsigned i = 0; i < bytes; ++i) bits |= static_cast<std::uint32_t>(data[i]) << (8U * i);
    return bits;
}

STRIX_LOWPREC_HD unsigned nibble(unsigned byte, std::size_t index) noexcept {
    return (byte >> (4U * static_cast<unsigned>(index % 2U))) & 15U;
}

template <class Storage>
STRIX_LOWPREC_HD float sp_value(const Bound& bound, const std::uint8_t* row, std::size_t column) noexcept {
    const auto* metadata = static_cast<const std::uint8_t*>(bound.view.metadata);
    const auto* block = row + (column / Storage::elements) * Storage::bytes;
    const auto j = static_cast<unsigned>(column % Storage::elements);
    const auto code = Storage::code(block, j);
    const auto base = static_cast<std::int8_t>(metadata[4]);
    const auto scale = weight::scalar_float::u2f(
        weight::sp::scale_bits(Storage::scale_byte(block, j / Storage::group), base));
    const auto magnitude = static_cast<float>(metadata[8U + (code & (Storage::levels - 1U))]) * scale;
    return (code >> (Storage::bits - 1U)) != 0U ? -magnitude : magnitude;
}

} // namespace detail

// Q4K's packed subblock scale and minimum. Also used by the Q5K layout.
struct Q4KFactors {
    unsigned scale;
    unsigned minimum;
};

STRIX_LOWPREC_HD Q4KFactors q4k_factors(const std::uint8_t* packed, unsigned group) noexcept {
    if (group < 4U) return {packed[group] & 63U, packed[group + 4U] & 63U};
    return {(packed[group + 4U] & 15U) | ((static_cast<unsigned>(packed[group - 4U]) >> 6U) << 4U),
            (static_cast<unsigned>(packed[group + 4U]) >> 4U) | ((static_cast<unsigned>(packed[group]) >> 6U) << 4U)};
}

// Raw bits for scalar and nibble-packed operands. SP and Q4K use dedicated
// inline-block readers.
STRIX_LOWPREC_HD std::uint32_t raw_code(const Bound& bound, std::size_t row, std::size_t column,
                                       std::size_t plane = 0) noexcept {
    const auto* data = detail::row_data(bound, row, plane);
    switch (bound.operand.format) {
        case Format::int4:
        case Format::nvfp4: return detail::nibble(data[column / 2U], column);
        case Format::int8:
        case Format::fp8_e4m3:
        case Format::fp8_e5m2: return data[column * bound.view.column_stride_bytes];
        case Format::bf16:
        case Format::fp16: return detail::load_le(data + column * bound.view.column_stride_bytes, 2);
        case Format::fp32: return detail::load_le(data + column * bound.view.column_stride_bytes, 4);
        default: return 0;
    }
}

// Sign-extended code for the planar INT4 and INT8 formats.
STRIX_LOWPREC_HD int code(const Bound& bound, std::size_t row, std::size_t column,
                         std::size_t plane = 0) noexcept {
    const auto q = static_cast<int>(raw_code(bound, row, column, plane));
    const auto limit = bound.operand.format == Format::int4 ? 8 : 128;
    return q < limit ? q : q - 2 * limit;
}

// Raw bits from a separate scale plane, including the NVFP4 E4M3 block scale.
STRIX_LOWPREC_HD std::uint32_t raw_scale(const Bound& bound, std::size_t row, std::size_t column,
                                        std::size_t plane = 0) noexcept {
    const auto spec = bound.operand.scales;
    unsigned scale_bytes;
    switch (spec.encoding) {
        case ScaleEncoding::fp32: scale_bytes = 4; break;
        case ScaleEncoding::fp16: scale_bytes = 2; break;
        case ScaleEncoding::e4m3:
        case ScaleEncoding::e8m0: scale_bytes = 1; break;
        default: return 0;
    }
    const auto& view = bound.view;
    auto* data = static_cast<const std::uint8_t*>(view.scales);
    // No `using enum` here: the enumerator `row` would hide the row parameter.
    if (spec.granularity != ScaleGranularity::tensor && spec.granularity != ScaleGranularity::channel)
        data += plane * view.scale_plane_stride_bytes + row * view.scale_row_stride_bytes;
    if (spec.granularity == ScaleGranularity::group) data += (column / spec.group_size) * scale_bytes;
    if (spec.granularity == ScaleGranularity::channel) data += column * scale_bytes;
    return detail::load_le(data, scale_bytes);
}

// Sidecar scale, before any NVFP4 outer scale. Inline scales are part of value().
STRIX_LOWPREC_HD float scale(const Bound& bound, std::size_t row, std::size_t column,
                            std::size_t plane = 0) noexcept {
    const auto bits = raw_scale(bound, row, column, plane);
    namespace sf = weight::scalar_float;
    switch (bound.operand.scales.encoding) {
        case ScaleEncoding::fp32: return sf::u2f(bits);
        case ScaleEncoding::fp16: return weight::ieee_half::decode(static_cast<std::uint16_t>(bits));
        case ScaleEncoding::e4m3: return sf::e4m3(static_cast<std::uint8_t>(bits));
        case ScaleEncoding::e8m0: return sf::e8m0(static_cast<std::uint8_t>(bits));
        default: return 1.0F;
    }
}

// Logical FP32 value before any BF16 materialization by the selected body.
STRIX_LOWPREC_HD float value(const Bound& bound, std::size_t row, std::size_t column,
                            std::size_t plane = 0) noexcept {
    namespace sf = weight::scalar_float;
    namespace half = weight::ieee_half;
    const auto* data = detail::row_data(bound, row, plane);
    switch (bound.operand.format) {
        case Format::fp32: return sf::u2f(raw_code(bound, row, column, plane));
        case Format::fp16: return half::decode(static_cast<std::uint16_t>(raw_code(bound, row, column, plane)));
        case Format::bf16: return sf::u2f(raw_code(bound, row, column, plane) << 16U);
        case Format::int8:
        case Format::int4: return static_cast<float>(code(bound, row, column, plane)) * scale(bound, row, column, plane);
        case Format::fp8_e4m3:
        case Format::fp8_e5m2: {
            const auto bits = raw_code(bound, row, column, plane);
            const auto raw = bound.operand.format == Format::fp8_e4m3 ? sf::e4m3(static_cast<std::uint8_t>(bits))
                : half::decode(static_cast<std::uint16_t>(bits << 8U));
            return bound.operand.scales.encoding == ScaleEncoding::none ? raw : raw * scale(bound, row, column, plane);
        }
        case Format::nvfp4: {
            const auto outer = bound.view.outer_scales[bound.operand.scales.outer == ScaleGranularity::row ? row : 0U];
            return weight::microscaled::nvfp4_value(static_cast<std::uint8_t>(raw_code(bound, row, column, plane)),
                                                    scale(bound, row, column, plane), outer);
        }
        case Format::sp2: return detail::sp_value<weight::sp::SP2Storage>(bound, data, column);
        case Format::sp3: return detail::sp_value<weight::sp::SP3Storage>(bound, data, column);
        case Format::sp4:
        case Format::sp4t: return detail::sp_value<weight::sp::SP4Storage>(bound, data, column);
        case Format::q4k_a8: {
            constexpr auto info = format_info(Format::q4k_a8);
            constexpr auto group_size = info.default_scale.group_size;
            const auto* block = data + (column / info.block_elements) * info.block_bytes;
            const auto j = static_cast<unsigned>(column % info.block_elements);
            const auto group = j / group_size;
            const auto factors = q4k_factors(block + 4U, group);
            const auto q = detail::nibble(block[16U + (group / 2U) * group_size + j % group_size], group);
            const float d = half::decode(static_cast<std::uint16_t>(detail::load_le(block, 2)));
            const float min = half::decode(static_cast<std::uint16_t>(detail::load_le(block + 2U, 2)));
            return d * static_cast<float>(factors.scale) * static_cast<float>(q) -
                   min * static_cast<float>(factors.minimum);
        }
        case Format::int32: break;
    }
    return 0.0F; // Unreachable after a successful bind.
}

#undef STRIX_LOWPREC_HD

} // namespace operand

} // namespace strix::lowprec
