#include "strix/lowprec/reference.hpp"

#include "strix/lowprec/kv_q.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace strix::lowprec {
namespace {

namespace half = weight::ieee_half;
namespace microscaled = weight::microscaled;
namespace scalar = weight::scalar_float;
namespace sp = weight::sp;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b != 0U && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("low-precision reference extent overflow");
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("low-precision reference extent overflow");
    return a + b;
}

std::size_t ceil_div(std::size_t value, std::size_t divisor) {
    return value / divisor + static_cast<std::size_t>(value % divisor != 0U);
}

std::size_t code_row_bytes(Format format, std::size_t columns) {
    const auto info = format_info(format);
    if (info.packing == Packing::low_nibble_first) return ceil_div(columns, 2U);
    require(columns % info.block_elements == 0U, "low-precision format requires complete blocks");
    return checked_mul(columns / info.block_elements, info.block_bytes);
}

unsigned side_scale_bytes(ScaleEncoding encoding) {
    switch (encoding) {
        case ScaleEncoding::fp16: return 2U;
        case ScaleEncoding::fp32: return 4U;
        case ScaleEncoding::e4m3:
        case ScaleEncoding::e8m0: return 1U;
        default: return 0U;
    }
}

std::size_t scale_row_bytes(Operand operand, std::size_t columns) {
    const auto scale = operand.scales;
    const auto count = scale.granularity == ScaleGranularity::group ? ceil_div(columns, scale.group_size) :
                       scale.granularity == ScaleGranularity::channel ? columns : 1U;
    return checked_mul(count, side_scale_bytes(scale.encoding));
}

float amplitude(std::span<const float> values) {
    float result = 0.0F;
    for (float x : values) result = std::max(result, std::fabs(x));
    return result;
}

void store_le(std::uint8_t* destination, std::uint32_t bits, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
        destination[i] = static_cast<std::uint8_t>(bits >> (i * 8U));
}

// Only used with nonnegative, bounded results. The enclosing reference call
// installs nearest-even for the arithmetic that computes the ratio as well.
unsigned rounded_unsigned(double ratio, unsigned maximum) {
    return static_cast<unsigned>(std::nearbyint(std::clamp(ratio, 0.0, static_cast<double>(maximum))));
}

float decode_e5m2(std::uint8_t code) {
    return half::decode(static_cast<std::uint16_t>(static_cast<unsigned>(code) << 8U));
}

std::uint8_t encode_e5m2(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto magnitude = bits & 0x7fffffffU;
    const auto sign = static_cast<std::uint8_t>((bits >> 24U) & 0x80U);
    if (magnitude > 0x7f800000U) return static_cast<std::uint8_t>(sign | 0x7eU);
    // The virtual next finite code is 65536. Its midpoint with the largest
    // finite value, 57344, rounds to infinity on the even code.
    if (magnitude >= 0x47700000U) return static_cast<std::uint8_t>(sign | 0x7cU);
    const auto code = microscaled::detail::nearest_scaled_code<decode_e5m2, 0x7b>(
        std::fabs(static_cast<double>(value)), 1.0);
    return static_cast<std::uint8_t>(sign | code);
}

float stored_scale(std::uint8_t* destination, ScaleEncoding encoding, float amax, float limit) {
    const float desired = amax == 0.0F ? 1.0F : amax / limit;
    switch (encoding) {
        case ScaleEncoding::fp16: {
            std::uint16_t bits{};
            if (!half::encode_finite(desired, bits)) throw std::overflow_error("scale exceeds FP16");
            if (bits == 0U) bits = 1U;
            store_le(destination, bits, 2U);
            return half::decode(bits);
        }
        case ScaleEncoding::fp32: {
            const auto scale = std::max(desired, std::numeric_limits<float>::denorm_min());
            store_le(destination, std::bit_cast<std::uint32_t>(scale), 4U);
            return scale;
        }
        case ScaleEncoding::e8m0: {
            const int exponent = desired <= 0x1p-127F ? -127 : std::ilogb(desired);
            const int ceiling = desired > std::ldexp(1.0F, exponent) ? exponent + 1 : exponent;
            *destination = static_cast<std::uint8_t>(std::clamp(ceiling, -127, 127) + 127);
            return scalar::e8m0(*destination);
        }
        default: throw std::invalid_argument("scale has no scalar fixture encoder");
    }
}

template <int Maximum>
struct SymmetricCodes {
    static constexpr int qmax = Maximum;
    static constexpr int qmin = -Maximum;
};

void write_scaled_code(std::uint8_t* destination, Format format, std::size_t column, float x, float scale) {
    if (format == Format::fp8_e4m3 || format == Format::fp8_e5m2) {
        const double magnitude = std::fabs(static_cast<double>(x));
        const auto code = format == Format::fp8_e4m3
            ? microscaled::detail::nearest_scaled_code<scalar::e4m3, 0x7e>(magnitude, scale)
            : microscaled::detail::nearest_scaled_code<decode_e5m2, 0x7b>(magnitude, scale);
        destination[column] = static_cast<std::uint8_t>(code | (std::signbit(x) ? 0x80U : 0U));
        return;
    }
    const auto code = static_cast<std::uint8_t>(format == Format::int4
        ? weight::lowbit::quantise<SymmetricCodes<7>>(x, scale)
        : weight::lowbit::quantise<SymmetricCodes<127>>(x, scale));
    if (format == Format::int8) destination[column] = code;
    else destination[column / 2U] |= static_cast<std::uint8_t>((code & 0x0fU) << (4U * (column % 2U)));
}

constexpr auto q4k_info = format_info(Format::q4k_a8);
constexpr std::size_t q4k_group = q4k_info.default_scale.group_size;
constexpr std::size_t q4k_values = q4k_info.block_elements;
constexpr std::size_t q4k_groups = q4k_values / q4k_group;
constexpr std::size_t q4k_bytes = q4k_info.block_bytes;
constexpr std::size_t q4k_header_bytes = q4k_bytes - q4k_values / 2U;

// Deterministic fixture packer. Fit each affine group over the interval that
// contains the group's values and zero, then quantize the two factor planes.
// Compute the value codes against the stored (rounded) factors.
void pack_q4k_block(std::span<const float> input, std::uint8_t* out) {
    std::array<double, q4k_groups> steps{}, minima{};
    for (std::size_t g = 0; g < q4k_groups; ++g) {
        const auto group = input.subspan(g * q4k_group, q4k_group);
        const auto [lo, hi] = std::minmax_element(group.begin(), group.end());
        minima[g] = std::max(0.0, -static_cast<double>(*lo));
        steps[g] = (std::max(0.0, static_cast<double>(*hi)) + minima[g]) / 15.0;
    }
    const auto store_factor_base = [out](const auto& factors, std::size_t offset) {
        const auto value = static_cast<float>(*std::max_element(factors.begin(), factors.end()) / 63.0);
        std::uint16_t bits{};
        if (!half::encode_finite(value, bits)) throw std::overflow_error("Q4K factor base exceeds FP16");
        if (bits == 0U && value > 0.0F) bits = 1U;
        store_le(out + offset, bits, 2U);
        return static_cast<double>(half::decode(bits));
    };
    const double scale_base = store_factor_base(steps, 0U);
    const double min_base = store_factor_base(minima, 2U);
    for (std::size_t g = 0; g < q4k_groups; ++g) {
        const unsigned s = scale_base == 0.0 ? 0U : rounded_unsigned(steps[g] / scale_base, 63U);
        const unsigned m = min_base == 0.0 ? 0U : rounded_unsigned(minima[g] / min_base, 63U);
        auto* factors = out + 4U;
        if (g < 4U) {
            factors[g] = static_cast<std::uint8_t>(s);
            factors[g + 4U] = static_cast<std::uint8_t>(m);
        } else {
            factors[g - 4U] |= static_cast<std::uint8_t>((s & 48U) << 2U);
            factors[g] |= static_cast<std::uint8_t>((m & 48U) << 2U);
            factors[g + 4U] = static_cast<std::uint8_t>((s & 15U) | ((m & 15U) << 4U));
        }
        const double delta = scale_base * s;
        const double minimum = min_base * m;
        auto* codes = out + q4k_header_bytes + (g / 2U) * q4k_group;
        for (std::size_t lane = 0; lane < q4k_group; ++lane) {
            const unsigned code = delta == 0.0 ? 0U :
                rounded_unsigned((static_cast<double>(input[g * q4k_group + lane]) + minimum) / delta, 15U);
            if (g % 2U == 0U) codes[lane] = static_cast<std::uint8_t>(code);
            else codes[lane] |= static_cast<std::uint8_t>(code << 4U);
        }
    }
}

template <class Storage>
void pack_sp(ReferenceMatrix& result, std::span<const float> values) {
    auto header = sp::make_header<Storage>(values.data(), result.rows, result.columns,
                                          sp::default_table<Storage::bits>());
    const auto status = sp::encode_rows<Storage>(
        values.data(), result.rows, result.columns, header, result.codes.data());
    require(static_cast<bool>(status), "Strix Pack input must be finite");
    sp::mark_foldable<Storage>(header, result.codes.data(), result.rows, result.columns);
    header.write(result.metadata.data());
}

void pack_nvfp4(ReferenceMatrix& result, std::span<const float> values) {
    const bool tensor = result.operand.scales.outer == ScaleGranularity::tensor;
    constexpr auto block = microscaled::kNvfp4BlockColumns;
    const std::size_t full = result.columns / block * block;
    result.outer_scales.resize(tensor ? 1U : result.rows);
    if (tensor) result.outer_scales[0] = microscaled::nvfp4_outer_scale(amplitude(values));
    for (std::size_t row = 0; row < result.rows; ++row) {
        const auto input = values.subspan(row * result.columns, result.columns);
        if (!tensor) result.outer_scales[row] = microscaled::nvfp4_outer_scale(amplitude(input));
        const float outer = result.outer_scales[tensor ? 0U : row];
        auto codes = std::span(result.codes).subspan(row * result.code_stride, result.code_stride);
        auto scales = std::span(result.scales).subspan(row * result.scale_stride, result.scale_stride);
        if (full != 0U)
            microscaled::encode_nvfp4_row(input.first(full), outer, codes.first(full / 2U), scales.first(full / block));
        if (full != input.size()) {
            std::array<float, block> tail{};
            std::array<std::uint8_t, block / 2U> tail_codes{};
            const auto remaining = input.subspan(full);
            std::copy(remaining.begin(), remaining.end(), tail.begin());
            microscaled::encode_nvfp4_row(tail, outer, tail_codes, scales.last(1U));
            std::copy_n(tail_codes.begin(), codes.size() - full / 2U, codes.subspan(full / 2U).begin());
        }
    }
}

float scalar_code_limit(Format format) {
    switch (format) {
        case Format::int4: return 7.0F;
        case Format::int8: return 127.0F;
        case Format::fp8_e4m3: return 448.0F;
        case Format::fp8_e5m2: return 57344.0F;
        default: throw std::invalid_argument("format has no scalar scale limit");
    }
}

void pack_scaled(ReferenceMatrix& result, std::span<const float> values) {
    const auto scale = result.operand.scales;
    const auto scale_bytes = side_scale_bytes(scale.encoding);
    const auto limit = scalar_code_limit(result.operand.format);
    const bool tensor = scale.granularity == ScaleGranularity::tensor;
    const bool channel = scale.granularity == ScaleGranularity::channel;
    const auto group_width = scale.granularity == ScaleGranularity::group ? scale.group_size : result.columns;
    const float tensor_multiplier = tensor ? stored_scale(result.scales.data(), scale.encoding, amplitude(values), limit) : 1.0F;
    if (channel) {
        for (std::size_t column = 0; column < result.columns; ++column) {
            float amax = 0.0F;
            for (std::size_t row = 0; row < result.rows; ++row)
                amax = std::max(amax, std::fabs(values[row * result.columns + column]));
            const float multiplier = stored_scale(result.scales.data() + column * scale_bytes, scale.encoding, amax, limit);
            for (std::size_t row = 0; row < result.rows; ++row)
                write_scaled_code(result.codes.data() + row * result.code_stride, result.operand.format,
                                  column, values[row * result.columns + column], multiplier);
        }
        return;
    }
    for (std::size_t row = 0; row < result.rows; ++row) {
        const auto input = values.subspan(row * result.columns, result.columns);
        auto* codes = result.codes.data() + row * result.code_stride;
        auto* scales = result.scales.data() + row * result.scale_stride;
        for (std::size_t first = 0; first < input.size();) {
            const auto group = input.subspan(first, std::min(group_width, input.size() - first));
            const float multiplier = tensor ? tensor_multiplier :
                stored_scale(scales + (first / group_width) * scale_bytes, scale.encoding, amplitude(group), limit);
            for (std::size_t i = 0; i < group.size(); ++i)
                write_scaled_code(codes, result.operand.format, first + i, group[i], multiplier);
            first += group.size();
        }
    }
}

std::uint16_t encode_binary16(Format format, float value) {
    return format == Format::bf16 ? scalar::bf16_encode(value) : weight::lowbit::f32_to_f16_bits(value);
}

void pack_unscaled(ReferenceMatrix& result, std::span<const float> values) {
    auto* bytes = result.codes.data();
    const auto format = result.operand.format;
    for (float x : values) {
        switch (format) {
            case Format::fp32:
                store_le(bytes, std::bit_cast<std::uint32_t>(x), 4U);
                bytes += 4U;
                break;
            case Format::bf16:
            case Format::fp16:
                store_le(bytes, encode_binary16(format, x), 2U);
                bytes += 2U;
                break;
            case Format::fp8_e4m3: *bytes++ = scalar::e4m3_encode(x); break;
            case Format::fp8_e5m2: *bytes++ = encode_e5m2(x); break;
            default: throw std::invalid_argument("invalid unscaled low-precision format");
        }
    }
}

std::size_t row_extent(std::size_t rows, std::size_t stride, std::size_t width) {
    return rows == 0U ? 0U : checked_add(checked_mul(rows - 1U, stride), width);
}

void validate_strides(std::size_t width, std::size_t rows, std::size_t planes, std::size_t row_stride,
                      std::size_t plane_stride) {
    require(row_stride >= width, "low-precision row stride is too small");
    const auto plane_bytes = row_extent(rows, row_stride, width);
    require(planes <= 1U || plane_stride >= plane_bytes, "low-precision plane stride is too small");
    (void)row_extent(planes, plane_stride, plane_bytes);
}

bool is_sp(Format format) {
    return format_info(format).packing == Packing::sp_superblock;
}

struct MatrixReader {
    Operand operand;
    lowprec::operand::Bound bound{};

    MatrixReader(Operand descriptor, OperandView image, std::size_t rows, std::size_t columns, std::size_t planes)
        : operand(descriptor) {
        require(valid(operand) && columns != 0U, "invalid low-precision input descriptor");
        if (rows == 0U) return;
        require(lowprec::operand::bind(operand, image, rows, columns, bound, planes),
                "invalid low-precision operand view");
        if (!is_sp(operand.format)) return;

        const auto* metadata = static_cast<const std::uint8_t*>(bound.view.metadata);
        sp::Header header;
        const auto* status = sp::Header::read({metadata, sp::kHeaderBytes},
                                              format_info(operand.format).bits_per_value, header);
        require(*status == '\0', status);
        if (operand.format == Format::sp4t)
            require(header.table == sp::default_table<4>(), "SP4T requires its fixed table");
    }

    [[nodiscard]] const std::uint8_t* row_data(std::size_t row) const {
        return static_cast<const std::uint8_t*>(bound.view.data) + row * bound.view.row_stride_bytes;
    }

    [[nodiscard]] float scale_at(std::size_t plane, std::size_t row, std::size_t column) const {
        return lowprec::operand::scale(bound, row, column, plane);
    }

    [[nodiscard]] int signed_code(std::size_t plane, std::size_t row, std::size_t column) const {
        return lowprec::operand::code(bound, row, column, plane);
    }

    [[nodiscard]] float outer_at(std::size_t row) const {
        return bound.view.outer_scales[operand.scales.outer == ScaleGranularity::tensor ? 0U : row];
    }

    [[nodiscard]] float raw_float(std::size_t plane, std::size_t row, std::size_t column) const {
        const auto bits = static_cast<std::uint8_t>(lowprec::operand::raw_code(bound, row, column, plane));
        if (operand.format == Format::nvfp4) return scalar::e2m1(bits);
        return operand.format == Format::fp8_e5m2 ? decode_e5m2(bits) : scalar::e4m3(bits);
    }

    [[nodiscard]] float at(std::size_t plane, std::size_t row, std::size_t column) const {
        return lowprec::operand::value(bound, row, column, plane);
    }
};

std::size_t scale_run_end(Scale scale, std::size_t first, std::size_t width) {
    if (scale.granularity == ScaleGranularity::channel) return first + 1U;
    if (scale.granularity != ScaleGranularity::group) return width;
    return first + std::min(scale.group_size - first % scale.group_size, width - first);
}

std::int32_t checked_dot_add(std::int32_t sum, int left, int right) {
    const auto next = static_cast<std::int64_t>(sum) + static_cast<std::int64_t>(left) * right;
    if (next < std::numeric_limits<std::int32_t>::min() || next > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("low-precision integer dot exceeds INT32");
    return static_cast<std::int32_t>(next);
}

std::int32_t integer_dot(const auto& a, const auto& b, std::size_t first, std::size_t end) {
    std::int32_t result = 0;
    for (std::size_t i = first; i < end; ++i) result = checked_dot_add(result, a(i), b(i));
    return result;
}

float grouped_integer_dot(const MatrixReader& a, std::size_t plane_a, std::size_t row_a,
                          const MatrixReader& b, std::size_t plane_b, std::size_t row_b, std::size_t width) {
    const auto left = [&](std::size_t col) { return a.signed_code(plane_a, row_a, col); };
    const auto right = [&](std::size_t col) { return b.signed_code(plane_b, row_b, col); };
    float result = 0.0F;
    for (std::size_t first = 0; first < width;) {
        const auto end = std::min(scale_run_end(a.operand.scales, first, width),
                                  scale_run_end(b.operand.scales, first, width));
        const float scale = a.scale_at(plane_a, row_a, first) * b.scale_at(plane_b, row_b, first);
        result = std::fma(static_cast<float>(integer_dot(left, right, first, end)), scale, result);
        first = end;
    }
    return result;
}

float floating_dot(const MatrixReader& a, std::size_t plane_a, std::size_t row_a,
                   const MatrixReader& b, std::size_t plane_b, std::size_t row_b, std::size_t width) {
    float result = 0.0F;
    for (std::size_t i = 0; i < width; ++i) result = std::fma(a.at(plane_a, row_a, i), b.at(plane_b, row_b, i), result);
    return result;
}

moe_q4k_a8::QuantizedRow q4k_activation_row(const MatrixReader& input, std::size_t row, std::size_t width) {
    moe_q4k_a8::QuantizedRow result;
    result.codes.resize(width);
    result.sums.resize(width / q4k_group);
    result.deltas.resize(width / q4k_group);
    for (std::size_t i = 0; i < width; ++i) {
        const auto code = input.signed_code(0U, row, i);
        result.codes[i] = static_cast<std::int8_t>(code);
        result.sums[i / q4k_group] += code;
    }
    for (std::size_t g = 0; g < result.deltas.size(); ++g)
        result.deltas[g] = input.scale_at(0U, row, g * q4k_group);
    return result;
}

class MatrixWriter {
public:
    MatrixWriter(Format format, OutputView view, std::size_t rows, std::size_t columns, std::size_t planes)
        : format_(format), view_(view), element_bytes_(format_info(format).block_bytes) {
        const auto width = checked_mul(columns, element_bytes_);
        if (view_.row_stride_bytes == 0U) view_.row_stride_bytes = width;
        if (rows == 0U) return;
        require(view_.data != nullptr, "low-precision output pointer is null");
        validate_strides(width, rows, planes, view_.row_stride_bytes, view_.plane_stride_bytes);
    }

    void store(std::size_t plane, std::size_t row, std::size_t column, float value) const {
        if (format_ == Format::fp32) {
            store_le(address(plane, row, column), std::bit_cast<std::uint32_t>(value), 4U);
        } else {
            store_le(address(plane, row, column), encode_binary16(format_, value), 2U);
        }
    }

    void store_integer(std::size_t row, std::size_t column, std::int32_t value) const {
        store_le(address(0U, row, column), std::bit_cast<std::uint32_t>(value), 4U);
    }

private:
    [[nodiscard]] std::uint8_t* address(std::size_t plane, std::size_t row, std::size_t column) const {
        return static_cast<std::uint8_t*>(view_.data) + plane * view_.plane_stride_bytes +
               row * view_.row_stride_bytes + column * element_bytes_;
    }

    Format format_;
    OutputView view_;
    unsigned element_bytes_;
};

bool narrow_float(Format format) {
    return format == Format::fp8_e4m3 || format == Format::fp8_e5m2 || format == Format::nvfp4;
}

float kv_code_limit(Format format) {
    return format == Format::nvfp4 ? 6.0F : scalar_code_limit(format);
}

template <class Decode>
float rounded_code(float value, std::uint8_t code, unsigned magnitude_mask, Rounding rounding, Decode decode) {
    if (rounding == Rounding::toward_zero && (code & magnitude_mask) != 0U &&
        std::fabs(decode(code)) > std::fabs(value)) --code;
    return decode(code);
}

struct FormedOperand {
    Format format;
    Rounding rounding;
    float scale;

    FormedOperand(Format format_arg, Rounding mode, std::span<const float> source)
        : format(format_arg), rounding(mode), scale(amplitude(source) / kv_code_limit(format)) {
        require(std::all_of(source.begin(), source.end(), [](float x) { return std::isfinite(x); }),
                "formed KV operands require finite input");
    }

    [[nodiscard]] float ratio(float input) const { return scale == 0.0F ? 0.0F : input / scale; }

    [[nodiscard]] int integer(float input) const {
        const float limit = kv_code_limit(format);
        const float value = std::clamp(ratio(input), -limit, limit);
        return static_cast<int>(rounding == Rounding::toward_zero ? std::trunc(value) : std::nearbyint(value));
    }

    [[nodiscard]] float low_float(float input) const {
        const float value = ratio(input);
        if (format == Format::nvfp4)
            return rounded_code(value, scalar::e2m1_encode(value), 0x07U, rounding, scalar::e2m1);
        if (format == Format::fp8_e4m3)
            return rounded_code(value, scalar::e4m3_encode(value), 0x7fU, rounding, scalar::e4m3);
        const float limited = std::clamp(value, -57344.0F, 57344.0F);
        return rounded_code(limited, encode_e5m2(limited), 0x7fU, rounding, decode_e5m2);
    }
};

float bf16_score(std::span<const float> query, const MatrixReader& keys, std::size_t head, std::size_t row) {
    float score = 0.0F;
    for (std::size_t first = 0; first < query.size();) {
        const auto end = first + std::min(std::size_t{kv_q::group_size}, query.size() - first);
        float partial = 0.0F;
        for (auto i = first; i < end; ++i)
            partial = std::fma(scalar::bf16_round(query[i]), scalar::bf16_round(keys.at(head, row, i)), partial);
        score += partial;
        first = end;
    }
    return score;
}

float formed_score(std::span<const float> query, const FormedOperand& formed, const MatrixReader& keys,
                   std::size_t head, std::size_t row, Accumulate accumulate) {
    const auto format = keys.operand.format;
    const auto width = query.size();
    float score = 0.0F;
    for (std::size_t first = 0; first < width;) {
        auto end = scale_run_end(keys.operand.scales, first, width);
        float scale = keys.scale_at(head, row, first);
        float partial = 0.0F;
        if (format == Format::nvfp4) {
            // The block-scaled product consumes four E4M3 scales before its
            // FP32 partial is multiplied by the common outer scale.
            constexpr auto nvfp4_dot_columns = 4U * microscaled::kNvfp4BlockColumns;
            end = first + std::min(nvfp4_dot_columns, width - first);
            scale = keys.outer_at(row);
            for (auto i = first; i < end; ++i) {
                const auto k = keys.raw_float(head, row, i) * keys.scale_at(head, row, i);
                partial = std::fma(formed.low_float(query[i]), k, partial);
            }
        } else if (detail::integer_codes(format)) {
            const auto a = [&](std::size_t i) { return formed.integer(query[i]); };
            const auto b = [&](std::size_t i) { return keys.signed_code(head, row, i); };
            if (accumulate == Accumulate::i32_then_fp32) partial = static_cast<float>(integer_dot(a, b, first, end));
            else
                for (auto i = first; i < end; ++i)
                    partial = std::fma(static_cast<float>(a(i)), static_cast<float>(b(i)), partial);
        } else {
            end = first + std::min(std::size_t{32}, end - first);
            for (auto i = first; i < end; ++i)
                partial = std::fma(formed.low_float(query[i]), keys.raw_float(head, row, i), partial);
        }
        score = std::fma(partial, formed.scale * scale, score);
        first = end;
    }
    return score;
}

struct KvTile {
    std::array<float, kv_q::tile_rows> probabilities{};
    std::array<std::size_t, kv_q::tile_rows> rows{};
    std::array<bool, kv_q::tile_rows> visible{};
    std::size_t size{};
};

void update_values(const KvTile& tile, const MatrixReader& values, std::size_t head, std::span<float> output,
                   float alpha, const KvQReadContract& contract, bool bfloat) {
    const auto format = values.operand.format;
    const bool integer = detail::integer_codes(format);
    const bool quantize = !bfloat && contract.rounding != Rounding::none && (integer || narrow_float(format));
    if (!quantize) {
        for (std::size_t column = 0; column < output.size(); ++column) {
            float partial = 0.0F;
            for (std::size_t j = 0; j < tile.size; ++j) {
                if (tile.probabilities[j] == 0.0F) continue;
                const auto p = tile.probabilities[j];
                const auto v = values.at(head, tile.rows[j], column);
                partial = bfloat ? std::fma(scalar::bf16_round(p), scalar::bf16_round(v), partial) : std::fma(p, v, partial);
            }
            output[column] = alpha * output[column] + partial;
        }
        return;
    }

    for (std::size_t first = 0; first < output.size();) {
        const auto end = scale_run_end(values.operand.scales, first, output.size());
        std::array<float, kv_q::tile_rows> weighted{};
        for (std::size_t j = 0; j < tile.size; ++j) {
            if (tile.probabilities[j] == 0.0F) continue;
            float scale = values.scale_at(head, tile.rows[j], first);
            if (format == Format::nvfp4) scale *= values.outer_at(tile.rows[j]);
            weighted[j] = tile.probabilities[j] * scale;
        }
        const FormedOperand formed(format, contract.rounding, weighted);
        for (std::size_t column = first; column < end; ++column) {
            float partial = 0.0F;
            if (integer && contract.accumulate == Accumulate::i32_then_fp32) {
                const auto a = [&](std::size_t j) { return formed.integer(weighted[j]); };
                const auto b = [&](std::size_t j) {
                    return tile.visible[j] ? values.signed_code(head, tile.rows[j], column) : 0;
                };
                partial = static_cast<float>(integer_dot(a, b, 0U, tile.size));
            } else {
                for (std::size_t j = 0; j < tile.size; ++j) {
                    if (weighted[j] == 0.0F) continue;
                    const auto p = integer ? static_cast<float>(formed.integer(weighted[j])) : formed.low_float(weighted[j]);
                    const auto v = integer ? static_cast<float>(values.signed_code(head, tile.rows[j], column))
                                           : values.raw_float(head, tile.rows[j], column);
                    partial = std::fma(p, v, partial);
                }
            }
            output[column] = std::fma(partial, formed.scale, alpha * output[column]);
        }
        first = end;
    }
}

void read_kv(const KvQReadContract& contract, const KvQReadArgs& args, bool fallback) {
    require(valid(contract) && args.head_dim != 0U && args.value_dim != 0U &&
            args.query_heads != 0U && args.kv_heads != 0U && args.query_heads % args.kv_heads == 0U &&
            std::isfinite(args.softmax_scale), "invalid low-precision KV read");
    if (args.query_rows == 0U) return;
    require(args.query_rows - 1U <= std::numeric_limits<std::uint64_t>::max() - args.query_position &&
            (args.kv_rows == 0U || args.kv_rows - 1U <= std::numeric_limits<std::uint64_t>::max() - args.kv_position),
            "KV logical position overflow");
    const auto physical = args.selection.map == nullptr ? args.kv_rows : args.selection.physical_rows;
    require(args.kv_rows == 0U || physical != 0U, "KV row map has no physical rows");
    const MatrixReader q(contract.q, args.q, args.query_rows, args.head_dim, args.query_heads);
    const MatrixReader k(contract.k, args.k, physical, args.head_dim, args.kv_heads);
    const MatrixReader v(contract.v, args.v, physical, args.value_dim, args.kv_heads);
    const MatrixWriter out(contract.output, args.output, args.query_rows, args.value_dim, args.query_heads);
    const bool bfloat = fallback || (contract.k.format == Format::bf16 && contract.v.format == Format::bf16 &&
                                    contract.rounding == Rounding::nearest_even);
    const auto k_format = contract.k.format;
    const bool integer = detail::integer_codes(k_format);
    const bool quantize = !bfloat && contract.rounding != Rounding::none && (integer || narrow_float(k_format));
    if (!bfloat && contract.accumulate == Accumulate::i32_then_fp32)
        require(integer && (quantize || detail::integer_codes(contract.q.format)),
                "integer KV score requires integer K and stored or quantized integer Q");

    std::vector<float> query(args.head_dim), output(args.value_dim);
    constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
    for (std::size_t q_head = 0; q_head < args.query_heads; ++q_head) {
        const auto kv_head = q_head / (args.query_heads / args.kv_heads);
        for (std::size_t row = 0; row < args.query_rows; ++row) {
            for (std::size_t i = 0; i < query.size(); ++i) query[i] = q.at(q_head, row, i);
            std::optional<FormedOperand> formed;
            if (quantize) formed.emplace(k_format, contract.rounding, std::span<const float>(query));
            const auto score = [&](std::size_t key) {
                if (bfloat) return bf16_score(query, k, kv_head, key);
                if (formed) return formed_score(query, *formed, k, kv_head, key, contract.accumulate);
                if (contract.accumulate == Accumulate::i32_then_fp32)
                    return grouped_integer_dot(q, q_head, row, k, kv_head, key, args.head_dim);
                return floating_dot(q, q_head, row, k, kv_head, key, args.head_dim);
            };
            std::fill(output.begin(), output.end(), 0.0F);
            float maximum = negative_infinity;
            float denominator = 0.0F;
            for (std::size_t first = 0; first < args.kv_rows;) {
                KvTile tile;
                tile.size = std::min(std::size_t{kv_q::tile_rows}, args.kv_rows - first);
                float tile_max = negative_infinity;
                bool any = false;
                for (std::size_t j = 0; j < tile.size; ++j) {
                    const auto logical = first + j;
                    const auto key = args.selection.map == nullptr ? logical : args.selection.map[logical];
                    if (key >= physical || !kv_q::key_visible(args, row, logical)) continue;
                    tile.rows[j] = key;
                    tile.visible[j] = true;
                    tile.probabilities[j] = score(key) * args.softmax_scale;
                    tile_max = std::fmax(tile_max, tile.probabilities[j]);
                    any = true;
                }
                first += tile.size;
                if (!any) continue;
                const float next = std::fmax(maximum, tile_max);
                const float alpha = std::exp(maximum - next);
                float tile_sum = 0.0F;
                for (std::size_t j = 0; j < tile.size; ++j) {
                    if (!tile.visible[j]) continue;
                    tile.probabilities[j] = std::exp(tile.probabilities[j] - next);
                    tile_sum += tile.probabilities[j];
                }
                denominator = denominator * alpha + tile_sum;
                maximum = next;
                update_values(tile, v, kv_head, output, alpha, contract, bfloat);
            }
            for (std::size_t i = 0; i < output.size(); ++i)
                out.store(q_head, row, i, denominator == 0.0F ? 0.0F : output[i] / denominator);
        }
    }
}

}  // namespace

OperandView ReferenceMatrix::view() const noexcept {
    return {codes.data(), scales.empty() ? nullptr : scales.data(),
            outer_scales.empty() ? nullptr : outer_scales.data(),
            format_info(operand.format).packing == Packing::sp_superblock ? metadata.data() : nullptr,
            code_stride, 0U, scale_stride, 0U, 0U};
}

ReferenceMatrix pack_reference(Operand operand, std::span<const float> values,
                               std::size_t rows, std::size_t columns) {
    require(valid(operand) && rows != 0U && columns != 0U, "invalid low-precision pack descriptor");
    require(values.size() == checked_mul(rows, columns), "low-precision pack source size mismatch");
    const weight::lowbit::NearestRounding rounding;
    ReferenceMatrix result{};
    result.operand = operand;
    result.rows = rows;
    result.columns = columns;
    result.code_stride = code_row_bytes(operand.format, columns);
    result.codes.resize(checked_mul(rows, result.code_stride));
    const auto granularity = operand.scales.granularity;
    const bool shared_scales = granularity == ScaleGranularity::tensor || granularity == ScaleGranularity::channel;
    const auto scales_per_row = scale_row_bytes(operand, columns);
    result.scale_stride = shared_scales ? 0U : scales_per_row;
    result.scales.resize(checked_mul(shared_scales ? 1U : rows, scales_per_row));
    if (granularity != ScaleGranularity::none)
        require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
                "scaled low-precision pack requires finite values");

    switch (operand.format) {
        case Format::sp2: pack_sp<sp::SP2Storage>(result, values); break;
        case Format::sp3: pack_sp<sp::SP3Storage>(result, values); break;
        case Format::sp4:
        case Format::sp4t: pack_sp<sp::SP4Storage>(result, values); break;
        case Format::nvfp4: pack_nvfp4(result, values); break;
        case Format::q4k_a8:
            for (std::size_t first = 0; first < values.size(); first += q4k_values)
                pack_q4k_block(values.subspan(first, q4k_values), result.codes.data() + first / q4k_values * q4k_bytes);
            break;
        default:
            if (granularity == ScaleGranularity::none) pack_unscaled(result, values);
            else pack_scaled(result, values);
            break;
    }
    return result;
}

std::vector<float> unpack_reference(Operand operand, OperandView view, std::size_t rows, std::size_t columns) {
    const weight::lowbit::NearestRounding rounding;
    const MatrixReader input(operand, view, rows, columns, 1U);
    std::vector<float> result(checked_mul(rows, columns));
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            result[row * columns + column] = input.at(0U, row, column);
    return result;
}

void gemm_q_reference(const GemmQContract& contract, const GemmQArgs& args) {
    require(valid(contract) && args.k != 0U, "invalid low-precision GEMM contract or width");
    if (args.m == 0U || args.n == 0U) return;
    const weight::lowbit::NearestRounding rounding;
    const MatrixReader a(contract.a, args.a, args.m, args.k, 1U);
    const MatrixReader b(contract.b, args.b, args.n, args.k, 1U);
    const MatrixWriter output(contract.output, args.output, args.m, args.n, 1U);
    for (std::size_t row = 0; row < args.m; ++row) {
        if (contract.b.format == Format::q4k_a8) {
            const auto activation = q4k_activation_row(a, row, args.k);
            const auto row_bytes = code_row_bytes(contract.b.format, args.k);
            for (std::size_t column = 0; column < args.n; ++column) {
                const auto weights = std::as_bytes(std::span(b.row_data(column), row_bytes));
                output.store(0U, row, column, moe_q4k_a8::evaluate_row(weights, activation));
            }
            continue;
        }
        for (std::size_t column = 0; column < args.n; ++column) {
            if (contract.accumulate == Accumulate::i32) {
                const auto left = [&](std::size_t i) { return a.signed_code(0U, row, i); };
                const auto right = [&](std::size_t i) { return b.signed_code(0U, column, i); };
                output.store_integer(row, column, integer_dot(left, right, 0U, args.k));
            } else {
                const auto value = contract.accumulate == Accumulate::i32_then_fp32
                    ? grouped_integer_dot(a, 0U, row, b, 0U, column, args.k)
                    : floating_dot(a, 0U, row, b, 0U, column, args.k);
                output.store(0U, row, column, value);
            }
        }
    }
}

void kv_q_reference(const KvQReadContract& contract, const KvQReadArgs& args) {
    const weight::lowbit::NearestRounding rounding;
    read_kv(contract, args, false);
}

void kv_q_bf16_fallback_reference(const KvQReadContract& contract, const KvQReadArgs& args) {
    const weight::lowbit::NearestRounding rounding;
    read_kv(contract, args, true);
}

}  // namespace strix::lowprec
