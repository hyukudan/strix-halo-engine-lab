#include <hip/hip_runtime.h>

#include "core/lowprec_hip/gemm_q.hpp"
#include "strix/hip_check.hpp"
#include "strix/lowprec/reference.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
namespace lp = strix::lowprec;
namespace backend = lp::hip_backend;
using strix::hip_check;

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count != 0U) hip_check(hipMalloc(&data_, count * sizeof(T)), "allocate fixture buffer");
    }
    explicit DeviceBuffer(std::span<const T> host) : DeviceBuffer(host.size()) {
        if (count_ != 0U) hip_check(hipMemcpy(data_, host.data(), count_ * sizeof(T), hipMemcpyHostToDevice), "upload fixture");
    }
    ~DeviceBuffer() { if (data_) (void)hipFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] T* data() const { return data_; }
    [[nodiscard]] std::size_t size() const { return count_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(count_);
        hip_check(hipMemcpy(host.data(), data_, count_ * sizeof(T), hipMemcpyDeviceToHost), "read back fixture");
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t count_;
};

struct DeviceMatrix {
    explicit DeviceMatrix(const lp::ReferenceMatrix& host)
        : codes(host.codes), scales(host.scales), outer(host.outer_scales),
          metadata(host.view().metadata ? std::span<const std::uint8_t>{host.metadata} : std::span<const std::uint8_t>{}),
          view(host.view()) {
        view.data = codes.data();
        view.scales = scales.data();
        view.outer_scales = outer.data();
        view.metadata = metadata.data();
    }

    DeviceBuffer<std::uint8_t> codes, scales;
    DeviceBuffer<float> outer;
    DeviceBuffer<std::uint8_t> metadata;
    lp::OperandView view;
};

std::vector<float> values(unsigned rows, unsigned inner, unsigned salt) {
    std::vector<float> result(std::size_t{rows} * inner);
    for (unsigned r = 0U; r < rows; ++r)
        for (unsigned k = 0U; k < inner; ++k) {
            const int code = static_cast<int>((r * 71U + k * 19U + r * k * 13U + salt) % 197U) - 98;
            result[std::size_t{r} * inner + k] = static_cast<float>(code) * (1.0F + static_cast<float>(r % 7U)) / 127.0F;
        }
    return result;
}

void pad(std::vector<std::uint8_t>& data, std::size_t& stride, std::size_t rows, unsigned padding) {
    if (stride == 0U) return;
    std::vector<std::uint8_t> pitched(rows * (stride + padding), 0xA5U);
    for (std::size_t row = 0U; row < rows; ++row)
        std::copy_n(data.data() + row * stride, stride, pitched.data() + row * (stride + padding));
    data.swap(pitched);
    stride += padding;
}

struct Stream {
    Stream() { hip_check(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking), "create fixture stream"); }
    ~Stream() { (void)hipStreamDestroy(handle); }
    hipStream_t handle = nullptr;
};

template <class T>
void verify(const std::vector<T>& expected, const std::vector<T>& actual, unsigned rows, unsigned cols,
            std::size_t stride, bool float_tolerance) {
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        bool equal = expected[i] == actual[i];
        if constexpr (std::is_same_v<T, float>) {
            const bool live = i / stride < rows && i % stride < cols;
            if (float_tolerance && live) {
                equal = std::isfinite(actual[i]) &&
                    std::fabs(expected[i] - actual[i]) <= 2e-4F * (1.0F + std::fabs(expected[i]));
            } else {
                equal = std::bit_cast<std::uint32_t>(expected[i]) == std::bit_cast<std::uint32_t>(actual[i]);
            }
        }
        if (!equal) {
            std::cerr << "output " << i / stride << ',' << i % stride << " expected " << expected[i]
                      << " got " << actual[i] << '\n';
            throw std::runtime_error("low-precision HIP output mismatch");
        }
    }
}

template <class T>
void run_case(lp::GemmQContract contract, lp::MatrixClass matrix, lp::Body body,
              unsigned rows, unsigned cols, unsigned inner, hipStream_t stream, bool pitched = false) {
    auto a = lp::pack_reference(contract.a, values(rows, inner, 71U), rows, inner);
    auto b = lp::pack_reference(contract.b, values(cols, inner, 17U), cols, inner);
    if (contract.accumulate == lp::Accumulate::i32) {
        // Include the signed code endpoints absent from the symmetric packer.
        if (contract.a.format == lp::Format::int4) a.codes[0] = b.codes[0] = 0x78U;
        else a.codes[0] = b.codes[0] = 0x80U;
    }
    if (pitched) {
        pad(a.codes, a.code_stride, rows, 3U);
        pad(b.codes, b.code_stride, cols, 5U);
        pad(a.scales, a.scale_stride, rows, 9U);
        pad(b.scales, b.scale_stride, cols, 7U);
    }
    const DeviceMatrix d_a(a), d_b(b);
    const std::size_t stride = cols + 3U;
    constexpr T canary = static_cast<T>(31337);
    const std::vector<T> initial((rows + 1U) * stride, canary);
    auto expected = initial;
    DeviceBuffer<T> out{std::span<const T>{initial}};
    const lp::GemmQArgs gpu{d_a.view, d_b.view, {out.data(), stride * sizeof(T)}, rows, cols, inner};
    auto host = lp::GemmQArgs{a.view(), b.view(), {expected.data(), stride * sizeof(T)}, rows, cols, inner};

    const lp::Resolution<lp::GemmQContract> resolved{{contract, "device-fixture", matrix, lp::Tier::fast}, body};
    const bool fallback = body == lp::Body::dequant_bf16;
    if (fallback) {
        if (backend::launch_gemm_q(resolved, gpu, stream) != hipErrorInvalidValue)
            throw std::runtime_error("BF16 fallback accepted missing workspace");
        verify(initial, out.download(), rows, cols, stride, false);
        constexpr lp::Operand bf16{lp::Format::bf16};
        const auto qa = lp::pack_reference(bf16, lp::unpack_reference(contract.a, a.view(), rows, inner), rows, inner);
        const auto qb = lp::pack_reference(bf16, lp::unpack_reference(contract.b, b.view(), cols, inner), cols, inner);
        host.a = qa.view();
        host.b = qb.view();
        lp::gemm_q_reference({bf16, bf16, lp::Accumulate::fp32, lp::Rounding::none, contract.output}, host);
    } else {
        lp::gemm_q_reference(contract, host);
    }

    const DeviceBuffer<std::uint16_t> scratch(fallback ? backend::bf16_workspace_elements(rows, cols, inner) : 0U);
    hip_check(backend::launch_gemm_q(resolved, gpu, stream, {scratch.data(), scratch.size()}), "launch low-precision GEMM");
    hip_check(hipStreamSynchronize(stream), "complete low-precision GEMM");
    verify(expected, out.download(), rows, cols, stride, fallback);
}

}  // namespace

int main() try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    int device = 0;
    hip_check(hipGetDevice(&device), "get fixture device");
    hipDeviceProp_t properties{};
    hip_check(hipGetDeviceProperties(&properties, device), "read fixture device properties");
    if (strix::hip::arch::base_name(properties.gcnArchName) != "gfx1151" || properties.warpSize != 32) return 77;
    const Stream stream;

    using lp::Accumulate;
    using lp::Format;
    using lp::ScaleEncoding;
    using lp::ScaleGranularity;
    for (const auto format : {Format::int8, Format::int4}) {
        const auto matrix = format == Format::int8 ? lp::MatrixClass::iu8 : lp::MatrixClass::iu4;
        const lp::Operand row{format, {ScaleGranularity::row, ScaleEncoding::fp32}};
        const lp::Operand a{format, {ScaleGranularity::group, ScaleEncoding::fp32, 32U}};
        const lp::Operand b{format, {ScaleGranularity::group, ScaleEncoding::fp16, 48U}};
        run_case<float>({row, b, Accumulate::i32_then_fp32}, matrix, lp::Body::native, 1U, 33U, 96U, stream.handle);
        run_case<float>({a, b, Accumulate::i32_then_fp32}, matrix, lp::Body::native, 65U, 67U, 79U, stream.handle, true);
        run_case<std::int32_t>({a, b, Accumulate::i32, lp::Rounding::none, Format::int32}, matrix,
                               lp::Body::native, 7U, 15U, 65U, stream.handle, true);
        run_case<std::uint16_t>({a, b, Accumulate::i32_then_fp32, lp::Rounding::none, Format::bf16}, matrix,
                                lp::Body::native, 19U, 23U, 64U, stream.handle);
    }

    const lp::Operand fp8{Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32}};
    const lp::Operand a8{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, 32U}};
    run_case<float>({fp8, fp8}, lp::MatrixClass::fp8_e4m3, lp::Body::dequant_bf16, 3U, 17U, 37U, stream.handle, true);
    run_case<float>({{Format::bf16}, {Format::nvfp4}}, lp::MatrixClass::nvfp4,
                    lp::Body::dequant_bf16, 33U, 129U, 64U, stream.handle);
    run_case<float>({{Format::fp16}, {Format::sp4}}, lp::MatrixClass::none,
                    lp::Body::dequant_bf16, 2U, 9U, lp::format_info(Format::sp4).block_elements, stream.handle);
    run_case<float>({a8, {Format::q4k_a8}, Accumulate::i32_then_fp32}, lp::MatrixClass::iu8,
                    lp::Body::dequant_bf16, 2U, 5U, lp::format_info(Format::q4k_a8).block_elements, stream.handle);
    std::cout << "low-precision HIP GEMM fixtures passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "low-precision HIP GEMM fixture failed: " << error.what() << '\n';
    return 1;
}
