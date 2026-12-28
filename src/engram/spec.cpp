#include "strix/engram/spec.hpp"

#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strix::engram {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

} // namespace

void validate(const Spec& s) {
    const std::size_t layers = s.layer_ids.size(), cols = s.columns();
    require(s.max_ngram_size >= 2U && s.heads_per_order >= 1U && layers != 0U, "Engram spec geometry");
    require(s.moduli.size() == layers * cols, "Engram spec: moduli are [layer][order][head]");
    require(s.multipliers.size() == layers * s.max_ngram_size, "Engram spec: multipliers are [layer][lookback]");
    for (const auto m : s.moduli) require(m != 0U, "Engram spec: zero modulus");
    require(!s.compress.empty() && s.valid_ids() <= s.compress.size(), "Engram spec: compress map");
    require(s.pad_token < s.valid_ids(), "Engram spec: pad token outside the compress map");
    require(s.row.elements != 0U && (s.row.scale != RowScale::e8m0_per32 || s.row.elements % 32U == 0U),
            "Engram spec: row format");
}

std::vector<std::uint64_t> column_offsets(const Spec& s) {
    const std::size_t layers = s.layer_ids.size(), cols = s.columns();
    std::vector<std::uint64_t> out(layers * cols);
    for (std::size_t e = 0; e < layers; ++e) {
        std::uint64_t sum = 0;
        for (std::size_t k = 0; k < cols; ++k) {
            out[e * cols + k] = sum;
            sum += s.moduli[e * cols + k];
        }
    }
    return out;
}

std::uint64_t layer_rows(const Spec& s, std::uint32_t e) {
    const std::size_t cols = s.columns();
    require(e < s.layers(), "Engram layer index");
    std::uint64_t sum = 0;
    for (std::size_t k = 0; k < cols; ++k) sum += s.moduli[e * cols + k];
    return sum;
}

std::uint64_t layer_row_base(const Spec& s, std::uint32_t e) {
    std::uint64_t base = 0;
    for (std::uint32_t i = 0; i < e; ++i) base += layer_rows(s, i);
    return base;
}

bool products_fit_int64(const Spec& s) {
    std::uint64_t max_id = s.compress[s.pad_token], max_mult = 0;
    for (std::uint32_t t = 0; t < s.valid_ids(); ++t) max_id = std::max<std::uint64_t>(max_id, s.compress[t]);
    for (const auto m : s.multipliers) max_mult = std::max(max_mult, m);
    constexpr std::uint64_t int64_max = 0x7FFF'FFFF'FFFF'FFFFULL;
    return max_mult == 0U || max_id <= int64_max / max_mult;
}

void decode_row(const RowFormat& fmt, std::span<const std::uint8_t> bytes, std::span<float> out) {
    require(bytes.size() == fmt.bytes() && out.size() == fmt.elements, "Engram row decode size");
    if (fmt.scale == RowScale::bf16) {
        for (std::uint32_t j = 0; j < fmt.elements; ++j) {
            const std::uint32_t lo = bytes[2U * j];
            const std::uint32_t hi = bytes[2U * j + 1U];
            out[j] = weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
        }
        return;
    }
    if (fmt.scale == RowScale::i8_bf16_per_row) {
        const std::uint32_t lo = bytes[fmt.elements];
        const std::uint32_t hi = bytes[fmt.elements + 1U];
        const float row_scale = weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
        for (std::uint32_t j = 0; j < fmt.elements; ++j) {
            const auto q = static_cast<std::int8_t>(bytes[j]);
            out[j] = static_cast<float>(q) * row_scale;
        }
        return;
    }
    const std::uint8_t* scales = bytes.data() + fmt.elements;
    float row_scale = 1.0F;
    if (fmt.scale == RowScale::f32_per_row) std::memcpy(&row_scale, scales, sizeof(float));
    for (std::uint32_t j = 0; j < fmt.elements; ++j) {
        const float v = weight::scalar_float::e4m3(bytes[j]);
        out[j] = fmt.scale == RowScale::e8m0_per32 ? v * weight::scalar_float::e8m0(scales[j / 32U])
               : fmt.scale == RowScale::f32_per_row ? v * row_scale
                                                    : v;
    }
}

void encode_bf16_row_to_i8_bf16(std::span<const std::uint8_t> bf16_bytes, std::span<std::uint8_t> out_i8_bf16,
                                std::uint32_t elements) {
    require(elements != 0U && bf16_bytes.size() == std::size_t{elements} * 2U &&
                out_i8_bf16.size() == std::size_t{elements} + 2U,
            "Engram i8_bf16 encode size");
    float amax = 0.0F;
    for (std::uint32_t j = 0; j < elements; ++j) {
        const std::uint32_t lo = bf16_bytes[2U * j];
        const std::uint32_t hi = bf16_bytes[2U * j + 1U];
        const float v = weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
        if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
    }
    if (!(amax > 0.0F)) {
        std::memset(out_i8_bf16.data(), 0, out_i8_bf16.size());
        return;
    }
    std::uint16_t scale_bits = weight::scalar_float::bf16_encode(amax / 127.0F);
    if (scale_bits == 0U) scale_bits = 0x0001U;  // smallest positive BF16 subnormal
    const float row_scale = weight::scalar_float::u2f(static_cast<std::uint32_t>(scale_bits) << 16U);
    const bool use_mul = row_scale >= 1.0e-30F;
    const float inv_scale = use_mul ? (1.0F / row_scale) : 0.0F;
    for (std::uint32_t j = 0; j < elements; ++j) {
        const std::uint32_t lo = bf16_bytes[2U * j];
        const std::uint32_t hi = bf16_bytes[2U * j + 1U];
        const float v = weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
        int q = 0;
        if (std::isfinite(v)) {
            const float scaled = use_mul ? (v * inv_scale) : (v / row_scale);
            const float rounded = std::nearbyintf(scaled);
            q = rounded >= 127.0F ? 127 : (rounded <= -127.0F ? -127 : static_cast<int>(rounded));
        }
        out_i8_bf16[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
    }
    out_i8_bf16[elements] = static_cast<std::uint8_t>(scale_bits & 0xFFU);
    out_i8_bf16[elements + 1U] = static_cast<std::uint8_t>(scale_bits >> 8U);
}

void decode_i8_bf16_row_to_bf16(std::span<const std::uint8_t> i8_bf16_bytes, std::span<std::uint8_t> out_bf16,
                                std::uint32_t elements) {
    require(elements != 0U && i8_bf16_bytes.size() == std::size_t{elements} + 2U &&
                out_bf16.size() == std::size_t{elements} * 2U,
            "Engram i8_bf16 decode size");
    const std::uint32_t lo = i8_bf16_bytes[elements];
    const std::uint32_t hi = i8_bf16_bytes[elements + 1U];
    const float row_scale = weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
    for (std::uint32_t j = 0; j < elements; ++j) {
        const float v = static_cast<float>(static_cast<std::int8_t>(i8_bf16_bytes[j])) * row_scale;
        const std::uint16_t b = weight::scalar_float::bf16_encode(v);
        out_bf16[2U * j] = static_cast<std::uint8_t>(b & 0xFFU);
        out_bf16[2U * j + 1U] = static_cast<std::uint8_t>(b >> 8U);
    }
}

} // namespace strix::engram
