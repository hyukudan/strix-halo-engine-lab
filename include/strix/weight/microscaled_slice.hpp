#pragma once

#include "strix/weight/formats/microscaled_matrix.hpp"
#include "strix/weight/typed_slice.hpp"

#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strix::weight {

enum class MicroscaledWire { unsupported, e4m3_f32, mxfp4_e8m0 };

using DecodeRowRange = std::function<void(std::size_t first, std::size_t last)>;
using DecodeRowExecutor = std::function<void(std::size_t rows, const DecodeRowRange&)>;

struct MicroscaledScaleSlice {
    std::string name;
    std::string_view wire_dtype;
    std::span<const std::uint64_t> shape;
    Slice payload;
};

// Read a complete logical matrix from separate indexed code and scale planes.
// Resolve the scale only after validating the request against the code shape.
template<class Fp8, class FindScale>
void read_microscaled_slice(std::string_view name, const Slice& code_slice,
                            std::span<const std::uint64_t> code_shape, MicroscaledWire format,
                            std::size_t first_element, std::span<float> out,
                            const microscaled::Mxfp4DecodePolicy& mxfp4,
                            const DecodeRowExecutor& execute,
                            const FindScale& find_scale) {
    if (format == MicroscaledWire::unsupported)
        throw std::invalid_argument("expected a matrix code plane, got " + std::string(name));
    const bool fp8 = format == MicroscaledWire::e4m3_f32;
    if (first_element != 0 || code_shape.size() != 2 || code_shape[0] == 0 || code_shape[1] == 0 ||
        !std::in_range<std::size_t>(code_shape[0]) ||
        code_shape[1] > std::numeric_limits<std::size_t>::max() / (fp8 ? 1U : 2U))
        throw std::invalid_argument("expected a complete quantized matrix");
    const auto rows = static_cast<std::size_t>(code_shape[0]);
    const auto packed_width = static_cast<std::size_t>(code_shape[1]);
    const auto columns = fp8 ? packed_width : packed_width * 2U;
    if (out.size() / columns != rows || out.size() % columns != 0)
        throw std::invalid_argument("output does not match logical matrix shape");

    constexpr auto block = microscaled::kMxfp4BlockColumns;
    const auto scale = find_scale();
    const auto scale_rows = fp8 ? Fp8::scale_rows(rows) : rows;
    const auto scale_columns = fp8 ? Fp8::scale_columns(columns) : columns / block;
    if (scale.shape.size() != 2 || scale.shape[0] != scale_rows || scale.shape[1] != scale_columns ||
        scale.wire_dtype != (fp8 ? "F32" : "F8_E8M0") || (!fp8 && columns % block != 0))
        throw std::invalid_argument("invalid scale plane for " + std::string(name));
    if (code_slice.range.bytes != rows * packed_width)
        throw std::invalid_argument("code slice does not match matrix shape");

    const auto read_codes = [](const Slice& slice, std::size_t count) {
        std::vector<std::uint8_t> bytes(count);
        if (const auto status = read_slice(slice, std::as_writable_bytes(std::span(bytes))); !status)
            throw std::runtime_error(status.detail);
        return bytes;
    };
    const auto codes = read_codes(code_slice, rows * packed_width);
    const auto schedule = [&](std::size_t count, const auto& work) {
        if (execute) execute(count, work);
        else microscaled::run_whole_matrix(count, work);
    };
    if (fp8) {
        std::vector<float> scales(scale_rows * scale_columns);
        RawTensor raw{};
        raw.name = scale.name;
        raw.wire_dtype = scale.wire_dtype;
        raw.payload = scale.payload;
        if (const auto status = read_float_slice(raw, scales); !status)
            throw std::runtime_error(status.detail);
        microscaled::dequantize_fp8_block_matrix<Fp8>(codes, scales, rows, columns, out, schedule);
    } else {
        const auto scale_count = scale_rows * scale_columns;
        if (scale.payload.range.bytes != scale_count)
            throw std::invalid_argument("scale slice does not match MXFP4 matrix shape");
        const auto scales = read_codes(scale.payload, scale_count);
        microscaled::dequantize_mxfp4_matrix(codes, scales, rows, columns, out, mxfp4, schedule);
    }
}

} // namespace strix::weight
