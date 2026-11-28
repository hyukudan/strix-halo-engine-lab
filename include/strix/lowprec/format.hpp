#pragma once

#include "strix/weight/decoder.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <cstdint>
#include <string_view>

namespace strix::lowprec {

enum class Format : std::uint8_t {
    bf16, fp16, int8, int4, fp8_e4m3, fp8_e5m2, nvfp4, sp2, sp3, sp4, sp4t, q4k_a8, fp32, int32,
};

enum class ScaleGranularity : std::uint8_t { none, tensor, row, group, token_head, channel };
enum class ScaleEncoding : std::uint8_t { none, fp16, fp32, e4m3, e8m0, sp, q4k };

struct Scale {
    ScaleGranularity granularity = ScaleGranularity::none;
    ScaleEncoding encoding = ScaleEncoding::none;
    unsigned group_size = 0; // Number of logical values per group when granularity is group.
    ScaleGranularity outer = ScaleGranularity::none; // Extra FP32 multiplier for NVFP4.

    constexpr bool operator==(const Scale&) const noexcept = default;
};

enum class Packing : std::uint8_t { scalar, low_nibble_first, sp_superblock, q4k_superblock };

struct FormatInfo {
    std::string_view name;
    unsigned bits_per_value;
    unsigned block_elements;
    unsigned block_bytes; // Includes inline scales. Separate planes and headers are additional.
    Packing packing;
    Scale default_scale;
    bool lossy; // Low-precision storage excluded from the EXACT reference.
};

namespace detail {

template <unsigned Bits>
constexpr FormatInfo sp_info(std::string_view name) noexcept {
    using Storage = weight::sp::Storage<Bits>;
    return {name, Bits, Storage::elements, Storage::bytes, Packing::sp_superblock,
            {ScaleGranularity::group, ScaleEncoding::sp, Storage::group}, true};
}

} // namespace detail

[[nodiscard]] constexpr FormatInfo format_info(Format format) noexcept {
    using enum ScaleGranularity;
    switch (format) {
        case Format::bf16: return {"bf16", 16, 1, 2, Packing::scalar, {}, false};
        case Format::fp16: return {"fp16", 16, 1, 2, Packing::scalar, {}, false};
        case Format::int8:
            return {"int8", 8, 1, 1, Packing::scalar, {group, ScaleEncoding::fp32}, true};
        case Format::int4:
            return {"int4", 4, 2, 1, Packing::low_nibble_first, {group, ScaleEncoding::fp32}, true};
        // E4M3 finite-only (bias 7); E5M2 with infinities (bias 15).
        case Format::fp8_e4m3: return {"fp8_e4m3", 8, 1, 1, Packing::scalar, {}, true};
        case Format::fp8_e5m2: return {"fp8_e5m2", 8, 1, 1, Packing::scalar, {}, true};
        case Format::nvfp4: {
            constexpr auto layout = weight::decoder_format(weight::DecoderFormat::nvfp4);
            return {"nvfp4", 4, layout.block_elements, layout.block_bytes, Packing::low_nibble_first,
                    {group, ScaleEncoding::e4m3, layout.group_elements, tensor}, true};
        }
        case Format::sp2: return detail::sp_info<2>("sp2");
        case Format::sp3: return detail::sp_info<3>("sp3");
        case Format::sp4: return detail::sp_info<4>("sp4");
        case Format::sp4t: return detail::sp_info<4>("sp4t");
        case Format::q4k_a8: {
            constexpr auto layout = weight::decoder_format(weight::DecoderFormat::q4_k);
            return {"q4k_a8", 4, layout.block_elements, layout.block_bytes, Packing::q4k_superblock,
                    {group, ScaleEncoding::q4k, 32}, true};
        }
        case Format::fp32: return {"fp32", 32, 1, 4, Packing::scalar, {}, false};
        case Format::int32: return {"int32", 32, 1, 4, Packing::scalar, {}, false};
    }
    return {"", 0, 0, 0, Packing::scalar, {}, true};
}

// Signed byte codes and two's-complement nibbles multiply their separate
// scale. INT4 and NVFP4 put the even element in the low nibble. NVFP4 uses
// E2M1 codes. SP4T uses the fixed table of the SP4 layout. q4k_a8 denotes
// the Q4K weight operand paired with separately stored group-32 A8.
struct Operand {
    Format format = Format::bf16;
    Scale scales = format_info(format).default_scale;

    constexpr bool operator==(const Operand&) const noexcept = default;
};

[[nodiscard]] constexpr bool valid(Operand operand) noexcept {
    using enum ScaleGranularity;
    const auto& scale = operand.scales;
    if (format_info(operand.format).name.empty() || operand.format == Format::int32) return false;
    switch (operand.format) {
        case Format::int8:
        case Format::int4:
        case Format::fp8_e4m3:
        case Format::fp8_e5m2: {
            const bool fp8 = operand.format == Format::fp8_e4m3 || operand.format == Format::fp8_e5m2;
            if (fp8 && scale == Scale{}) return true;
            const bool float_scale = scale.encoding == ScaleEncoding::fp16 || scale.encoding == ScaleEncoding::fp32;
            const bool exponent_scale = fp8 && scale.granularity == group && scale.encoding == ScaleEncoding::e8m0;
            if ((!float_scale && !exponent_scale) || scale.outer != none) return false;
            switch (scale.granularity) {
                case group:
                    return scale.group_size != 0 &&
                           scale.group_size % format_info(operand.format).block_elements == 0;
                case tensor:
                case row:
                case token_head:
                case channel: return scale.group_size == 0;
                case none: return false;
            }
            return false;
        }
        case Format::nvfp4: {
            auto expected = format_info(operand.format).default_scale;
            if (scale.outer == row) expected.outer = row;
            return scale == expected;
        }
        default: return scale == format_info(operand.format).default_scale;
    }
}

} // namespace strix::lowprec
