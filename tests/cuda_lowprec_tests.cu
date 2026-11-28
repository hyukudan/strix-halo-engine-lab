#include "../src/cuda/core/lowprec/gemm_q.cuh"
#include "strix/lowprec/reference.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace lp = strix::lowprec;
namespace gpu = strix::cuda::core::lowprec;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceBuffer {
public:
    DeviceBuffer(const void* source, std::size_t bytes) {
        if (bytes == 0U) return;
        check(cudaMalloc(&data, bytes), "allocate");
        if (const auto error = cudaMemcpy(data, source, bytes, cudaMemcpyHostToDevice); error != cudaSuccess) {
            (void)cudaFree(data);
            check(error, "upload");
        }
    }
    ~DeviceBuffer() { if (data) (void)cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data = nullptr;
};

std::vector<std::uint8_t> pad_rows(const std::vector<std::uint8_t>& source, std::size_t stride, std::size_t pad) {
    if (stride == 0U || pad == 0U) return source;
    const auto rows = source.size() / stride;
    std::vector<std::uint8_t> output(rows * (stride + pad), 0xffU);
    for (std::size_t row = 0; row < rows; ++row)
        std::copy_n(source.data() + row * stride, stride, output.data() + row * (stride + pad));
    return output;
}

class DeviceOperand {
public:
    DeviceOperand(const lp::ReferenceMatrix& source, std::size_t row_pad, bool column_padding)
        : DeviceOperand(source, row_pad, column_padding, code_image(source, row_pad, column_padding),
                        pad_rows(source.scales, source.scale_stride, row_pad)) {}

    lp::OperandView view;

private:
    static std::size_t code_step(const lp::ReferenceMatrix& source) {
        const auto format = lp::format_info(source.operand.format);
        require(format.packing == lp::Packing::scalar, "fixture column padding requires scalar storage");
        return static_cast<std::size_t>(format.block_bytes) + 1U;
    }

    static std::size_t code_row_size(const lp::ReferenceMatrix& source, std::size_t row_pad, bool column_padding) {
        return source.code_stride + row_pad + (column_padding ? source.columns - 1U : 0U);
    }

    static std::vector<std::uint8_t> code_image(const lp::ReferenceMatrix& source, std::size_t row_pad, bool column_padding) {
        if (!column_padding) return pad_rows(source.codes, source.code_stride, row_pad);
        const auto step = code_step(source);
        const auto stride = code_row_size(source, row_pad, column_padding);
        std::vector<std::uint8_t> output(source.rows * stride, 0xffU);
        for (std::size_t row = 0; row < source.rows; ++row)
            for (std::size_t col = 0; col < source.columns; ++col)
                std::copy_n(source.codes.data() + row * source.code_stride + col * (step - 1U), step - 1U,
                            output.data() + row * stride + col * step);
        return output;
    }

    DeviceOperand(const lp::ReferenceMatrix& source, std::size_t row_pad, bool column_padding,
                  const std::vector<std::uint8_t>& codes, const std::vector<std::uint8_t>& scales)
        : codes_(codes.data(), codes.size()), scales_(scales.data(), scales.size()),
          outer_(source.outer_scales.data(), source.outer_scales.size() * sizeof(float)),
          metadata_(source.metadata.data(), source.view().metadata ? source.metadata.size() : 0U) {
        view.data = codes_.data;
        view.scales = scales_.data;
        view.outer_scales = static_cast<const float*>(outer_.data);
        view.metadata = metadata_.data;
        view.row_stride_bytes = row_pad == 0U && !column_padding ? 0U : code_row_size(source, row_pad, column_padding);
        view.scale_row_stride_bytes = source.scale_stride == 0U || row_pad == 0U ? 0U : source.scale_stride + row_pad;
        view.column_stride_bytes = column_padding ? code_step(source) : 0U;
    }

    DeviceBuffer codes_, scales_, outer_, metadata_;
};

std::vector<float> values(std::size_t rows, std::size_t columns, std::size_t seed) {
    std::vector<float> output(rows * columns);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t k = 0; k < columns; ++k) {
            const auto sample = static_cast<int>((row * 7U + k * 13U + row * k * 3U + seed) % 17U) - 8;
            output[row * columns + k] = std::ldexp(static_cast<float>(sample), static_cast<int>((row + k / 16U) % 3U) - 3);
        }
    return output;
}

lp::Resolution<lp::GemmQContract> fixture_resolution(lp::GemmQContract contract, lp::MatrixClass matrix, lp::Body body) {
    lp::Candidate<lp::GemmQContract> candidate{};
    candidate.contract = contract;
    candidate.identity = "fixture-mma";
    candidate.matrix = matrix;
    candidate.fallback_identity = "fixture-dequant-bf16";
    return {candidate, body};
}

template <class T>
void compare(const lp::ReferenceMatrix& a, const lp::ReferenceMatrix& b, lp::GemmQContract contract,
             lp::MatrixClass matrix, lp::Body body, T sentinel, float tolerance,
             std::size_t row_pad = 0U, bool column_padding = false) {
    const auto m = a.rows, n = b.rows, k = a.columns, pitch = n + 3U;
    std::vector<T> expected(m * pitch, sentinel), actual = expected;
    const DeviceOperand da(a, row_pad, column_padding), db(b, row_pad, column_padding);
    DeviceBuffer buffer(actual.data(), actual.size() * sizeof(T));
    const lp::GemmQArgs device_args{da.view, db.view, {buffer.data, pitch * sizeof(T), 0U}, m, n, k};
    const lp::GemmQArgs host_args{a.view(), b.view(), {expected.data(), pitch * sizeof(T), 0U}, m, n, k};
    if (body == lp::Body::dequant_bf16) {
        constexpr lp::Operand bf16{lp::Format::bf16};
        auto a16 = lp::pack_reference(bf16, lp::unpack_reference(a.operand, a.view(), m, k), m, k);
        auto b16 = lp::pack_reference(bf16, lp::unpack_reference(b.operand, b.view(), n, k), n, k);
        const lp::GemmQContract fallback{bf16, bf16, lp::Accumulate::fp32, lp::Rounding::none, contract.output};
        lp::gemm_q_reference(fallback, {a16.view(), b16.view(), host_args.output, m, n, k});
    } else {
        lp::gemm_q_reference(contract, host_args);
    }
    check(gpu::gemm_q_enqueue(fixture_resolution(contract, matrix, body), device_args, nullptr), "launch gemm_q");
    check(cudaMemcpy(actual.data(), buffer.data, actual.size() * sizeof(T), cudaMemcpyDeviceToHost), "read gemm_q");
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t col = 0; col < pitch; ++col) {
            const auto i = row * pitch + col;
            bool equal = actual[i] == expected[i];
            if constexpr (std::is_same_v<T, float>) {
                if (col < n && tolerance > 0.0F)
                    equal = std::abs(actual[i] - expected[i]) <= tolerance * std::max(1.0F, std::abs(expected[i]));
            }
            if (!equal)
                throw std::runtime_error(std::string(lp::format_info(a.operand.format).name) + " x " +
                                         std::string(lp::format_info(b.operand.format).name) + " mismatch at row " +
                                         std::to_string(row) + " column " + std::to_string(col));
        }
}

void fallback() {
    constexpr lp::Operand a{lp::Format::int4, {lp::ScaleGranularity::group, lp::ScaleEncoding::fp16, 16U}};
    constexpr lp::Operand b{lp::Format::fp8_e5m2, {lp::ScaleGranularity::channel, lp::ScaleEncoding::fp32}};
    constexpr lp::GemmQContract contract{a, b};
    compare(lp::pack_reference(a, values(17U, 35U, 1U), 17U, 35U),
            lp::pack_reference(b, values(9U, 35U, 3U), 9U, 35U), contract, lp::MatrixClass::none,
            lp::Body::dequant_bf16, -12345.0F, 2.0e-5F, 5U);

    constexpr lp::Operand sp{lp::Format::sp4t};
    constexpr lp::Operand bf16{lp::Format::bf16};
    compare(lp::pack_reference(bf16, values(2U, 128U, 1U), 2U, 128U),
            lp::pack_reference(sp, values(3U, 128U, 3U), 3U, 128U), {bf16, sp}, lp::MatrixClass::none,
            lp::Body::dequant_bf16, -12345.0F, 2.0e-5F, 3U);

    constexpr lp::Operand a8{lp::Format::int8, {lp::ScaleGranularity::group, lp::ScaleEncoding::fp32, 32U}};
    constexpr lp::Operand q4k{lp::Format::q4k_a8};
    compare(lp::pack_reference(a8, values(3U, 256U, 2U), 3U, 256U),
            lp::pack_reference(q4k, values(5U, 256U, 5U), 5U, 256U), {a8, q4k, lp::Accumulate::i32_then_fp32},
            lp::MatrixClass::none, lp::Body::dequant_bf16, -12345.0F, 2.0e-5F, 1U);
}

void half_native() {
    constexpr lp::Operand bf16{lp::Format::bf16};
    constexpr lp::GemmQContract round_to_bf16{bf16, bf16, lp::Accumulate::fp32, lp::Rounding::none, lp::Format::bf16};
    compare(lp::pack_reference(bf16, values(5U, 19U, 1U), 5U, 19U),
            lp::pack_reference(bf16, values(11U, 19U, 3U), 11U, 19U), round_to_bf16, lp::MatrixClass::bf16,
            lp::Body::native, std::uint16_t{0x7fffU}, 0.0F, 3U, true);

    constexpr lp::Operand fp16{lp::Format::fp16};
    compare(lp::pack_reference(fp16, values(37U, 49U, 1U), 37U, 49U),
            lp::pack_reference(fp16, values(13U, 49U, 3U), 13U, 49U), {fp16, fp16}, lp::MatrixClass::fp16,
            lp::Body::native, -12345.0F, 0.0F);
}

void int8_native() {
    constexpr lp::Operand a{lp::Format::int8, {lp::ScaleGranularity::group, lp::ScaleEncoding::fp32, 19U}};
    constexpr lp::Operand b{lp::Format::int8, {lp::ScaleGranularity::group, lp::ScaleEncoding::fp16, 41U}};
    const lp::GemmQContract grouped{a, b, lp::Accumulate::i32_then_fp32};
    compare(lp::pack_reference(a, values(33U, 75U, 2U), 33U, 75U),
            lp::pack_reference(b, values(15U, 75U, 5U), 15U, 75U), grouped, lp::MatrixClass::int8,
            lp::Body::native, -12345.0F, 0.0F, 3U, true);

    constexpr std::size_t k = 1025U;
    auto one = lp::pack_reference(a, values(1U, k, 4U), 1U, k);
    std::fill(one.codes.begin(), one.codes.end(), std::uint8_t{0x80U});
    one.codes.back() = 1U;
    // The odd result exceeds the exact-integer range of FP32.
    const lp::GemmQContract raw{a, a, lp::Accumulate::i32, lp::Rounding::none, lp::Format::int32};
    compare(one, one, raw, lp::MatrixClass::int8, lp::Body::native, std::int32_t{-12345}, 0.0F);
}

void fp8_native() {
    constexpr lp::Operand e4m3{lp::Format::fp8_e4m3, {lp::ScaleGranularity::row, lp::ScaleEncoding::fp32}};
    constexpr lp::Operand e5m2{lp::Format::fp8_e5m2, {lp::ScaleGranularity::group, lp::ScaleEncoding::fp16, 29U}};
    const auto a = lp::pack_reference(e4m3, values(27U, 61U, 5U), 27U, 61U);
    const auto b = lp::pack_reference(e4m3, values(17U, 61U, 7U), 17U, 61U);
    const auto c = lp::pack_reference(e5m2, values(17U, 61U, 7U), 17U, 61U);
    constexpr float tolerance = 3.0e-4F;
    compare(a, b, {e4m3, e4m3}, lp::MatrixClass::fp8_e4m3, lp::Body::native, -12345.0F, tolerance, 3U);
    compare(a, c, {e4m3, e5m2}, lp::MatrixClass::fp8_e5m2, lp::Body::native, -12345.0F, tolerance);
    compare(c, a, {e5m2, e4m3}, lp::MatrixClass::fp8_e5m2, lp::Body::native, -12345.0F, tolerance);
    compare(c, c, {e5m2, e5m2}, lp::MatrixClass::fp8_e5m2, lp::Body::native, -12345.0F, tolerance);
}

void nvfp4_paths(bool native) {
    constexpr lp::Operand row{
        lp::Format::nvfp4, {lp::ScaleGranularity::group, lp::ScaleEncoding::e4m3, 16U, lp::ScaleGranularity::row}};
    constexpr lp::Operand tensor{lp::Format::nvfp4};
    const auto a = lp::pack_reference(row, values(21U, 80U, 1U), 21U, 80U);
    const auto b = lp::pack_reference(tensor, values(13U, 80U, 8U), 13U, 80U);
    const lp::GemmQContract contract{row, tensor};
    compare(a, b, contract, lp::MatrixClass::nvfp4, lp::Body::dequant_bf16, -12345.0F, 2.0e-5F, 3U);
    if (native)
        compare(a, b, contract, lp::MatrixClass::nvfp4, lp::Body::native, -12345.0F, 3.0e-4F, 3U);
}

void reject_invalid() {
    constexpr lp::Operand bf16{lp::Format::bf16};
    const auto resolution = fixture_resolution({bf16, bf16}, lp::MatrixClass::bf16, lp::Body::native);
    require(gpu::gemm_q_enqueue(resolution, {}, nullptr) == cudaErrorInvalidValue, "missing operands were admitted");
    lp::GemmQArgs empty{};
    empty.k = 1U;
    require(gpu::gemm_q_enqueue(resolution, empty, nullptr) == cudaSuccess, "empty output was refused");
}

}  // namespace

int main() {
    try {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && count == 0))
            return 77;
        check(status, "enumerate devices");
        lp::DeviceCaps caps{};
        check(gpu::gemm_q_device(caps), "query device capabilities");
        reject_invalid();
        fallback();
        if (caps.supports(lp::MatrixClass::bf16)) half_native();
        if (caps.supports(lp::MatrixClass::int8)) int8_native();
        if (caps.supports(lp::MatrixClass::fp8_e4m3)) fp8_native();
        const auto nvfp4_status = strix::cuda::arch::native_nvfp4_status();
        if (nvfp4_status != cudaErrorNotSupported) check(nvfp4_status, "query native NVFP4 image");
        nvfp4_paths(nvfp4_status == cudaSuccess);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
