#include "runtime.hpp"
#include "strix/weight/formats/ggml_exact.hpp"

#include <limits>

namespace strix::metal {
namespace {

using core::gpu_port::refuse;
using detail::Limits;
using detail::MatrixParameters;

std::size_t elements(const session::BufferSlice& data) {
    if (!data.bytes || data.bytes % sizeof(float))
        throw std::invalid_argument("invalid Metal FP32 extent");
    return data.bytes / sizeof(float);
}

std::uint32_t count(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("Metal row count");
    return static_cast<std::uint32_t>(value);
}

std::uint32_t row_count(const session::BufferSlice& data, std::uint32_t width) {
    const auto n = elements(data);
    if (!width || n % width) throw std::invalid_argument("invalid Metal row shape");
    return count(n / width);
}

struct Block {
    std::size_t elements, bytes;
};

Block geometry(MatrixFormat format) {
    switch (format) {
    case MatrixFormat::f32: return {1, sizeof(float)};
    case MatrixFormat::q8_0: return {32, 34};
    case MatrixFormat::q4_k: return {256, 144};
    case MatrixFormat::q6_k: return {256, 210};
    }
    refuse("Metal", "unsupported matrix format");
}

MatrixParameters parameters(const Matrix& matrix, std::uint32_t index_or_count) {
    const auto [block, bytes] = geometry(matrix.format);
    if (!matrix.rows || !matrix.width || matrix.width % block)
        throw std::invalid_argument("invalid Metal matrix shape or incomplete block");
    const auto blocks = matrix.width / block;
    if (blocks > std::numeric_limits<std::size_t>::max() / bytes) throw std::overflow_error("Metal matrix row");
    const auto last = blocks * bytes;
    if (matrix.row_bytes < last) throw std::invalid_argument("short Metal matrix pitch");
    if (matrix.rows - 1 > (std::numeric_limits<std::size_t>::max() - last) / matrix.row_bytes)
        throw std::overflow_error("Metal matrix extent");
    if (matrix.data.bytes != (matrix.rows - 1) * matrix.row_bytes + last)
        throw std::invalid_argument("invalid Metal matrix extent");
    return {matrix.width, matrix.rows, index_or_count, matrix.format, matrix.row_bytes};
}

std::size_t group_width(Limits limits) {
    const auto width = core::gpu_port::subgroup_width(limits.simd_width);
    if (!width || *width > limits.max_threads) refuse("Metal", "unsupported pipeline thread width");
    return *width;
}

} // namespace

void Matrix::upload(session::Backend& backend, session::Queue& queue, std::span<const std::byte> source) const {
    namespace ggml = weight::ggml_exact;
    (void)parameters(*this, 0);
    if (source.size() != data.bytes || !source.data() || data.offset % alignof(float))
        throw std::invalid_argument("invalid Metal matrix upload");
    const auto block = geometry(format);
    const auto check = [&](auto finite) {
        for (std::size_t r = 0; r < rows; ++r) {
            const auto* row = reinterpret_cast<const std::uint8_t*>(source.data() + r * row_bytes);
            for (std::size_t b = 0; b < width / block.elements; ++b)
                if (!finite(row + b * block.bytes)) throw std::invalid_argument("nonfinite Metal matrix");
        }
    };
    switch (format) {
    case MatrixFormat::f32:
        check([](const std::uint8_t* p) { return (ggml::load16(p + 2) & 0x7f80U) != 0x7f80U; });
        break;
    case MatrixFormat::q8_0: check(ggml::q8_0_finite); break;
    case MatrixFormat::q4_k: check(ggml::q4_k_finite); break;
    case MatrixFormat::q6_k: check(ggml::q6_k_finite); break;
    }
    backend.upload(queue, data, source);
}

namespace detail {

Dispatch Runtime::bind(const RmsNorm& op) {
    const auto params = core::gpu_port::rms_norm_parameters(elements(op.input), op.scale ? elements(*op.scale) : 0,
                                                            elements(op.output), op.width, op.epsilon);
    check_rms_norm(params, op.input.bytes);
    const auto input = view(checked(op.input));
    const auto output = view(checked(op.output));
    return rms(params, op.mode, input, op.scale ? view(checked(*op.scale)) : View{}, output);
}

Dispatch Runtime::bind(const Gather& op) {
    if (op.row >= op.weights.rows || elements(op.output) != op.weights.width)
        throw std::invalid_argument("invalid Metal gather row");
    const auto params = parameters(op.weights, op.row);
    const auto threads = group_width(driver_->limits(Kernel::gather));
    return {Kernel::gather, {View{}, view(checked(op.weights.data)), view(checked(op.output))}, params,
            1 + (params.width - 1) / threads, 1, threads};
}

Dispatch Runtime::bind(const Linear& op) {
    const auto rows = row_count(op.input, op.weights.width);
    if (row_count(op.output, op.weights.rows) != rows) throw std::invalid_argument("invalid Metal linear output");
    const auto params = parameters(op.weights, rows);
    if (group_width(driver_->limits(Kernel::linear)) != 32) refuse("Metal", "linear requires 32 SIMD lanes");
    // Up to eight live activations reuse a decoded weight. A tail never
    // requires an extra physical input or output row.
    return {Kernel::linear, {view(checked(op.input)), view(checked(op.weights.data)), view(checked(op.output))},
            params, params.rows, 1 + (rows - 1) / 8U, 32};
}

Dispatch Runtime::bind(const Rope& op) {
    const auto heads = row_count(op.input, op.width);
    const auto table = elements(op.interleaved);
    if (op.width % 2 || table % 2 || table > op.width || op.output.bytes != op.input.bytes)
        throw std::invalid_argument("invalid Metal RoPE shape");
    const auto threads = group_width(driver_->limits(Kernel::rope));
    // Include the inactive pairs so the out-of-place result has an exact tail.
    return {Kernel::rope, {view(checked(op.input)), view(checked(op.interleaved)), view(checked(op.output))},
            RopeParameters{op.width, heads, count(table / 2)}, 1 + (op.width / 2 - 1) / threads, heads, threads};
}

} // namespace detail
} // namespace strix::metal
