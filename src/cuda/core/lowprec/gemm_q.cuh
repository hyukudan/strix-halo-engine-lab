#pragma once

#include "warp_gemm.cuh"
#include "../../arch/native_nvfp4.hpp"

#include "strix/lowprec/resolver.hpp"

#include <initializer_list>
#include <limits>

namespace strix::cuda::core::lowprec {

namespace detail {

constexpr std::size_t ceil_div(std::size_t value, std::size_t divisor) {
    return value / divisor + static_cast<std::size_t>(value % divisor != 0U);
}

inline bool bind_output_stride(lp::OutputView& output, std::size_t width, std::size_t rows) {
    auto& stride = output.row_stride_bytes;
    if (stride == 0U) stride = width;
    const auto limit = std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(output.data);
    return stride >= width && width <= limit && rows - 1U <= (limit - width) / stride;
}

inline bool bind_args(const lp::GemmQContract& contract, lp::GemmQArgs& args) {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!args.output.data || args.m > max - kTileM || args.n > max - kTileN || args.k > max - 64U) return false;
    const auto output_size = lp::format_info(contract.output).block_bytes;
    if (args.n > max / output_size || !bind_output_stride(args.output, args.n * output_size, args.m))
        return false;
    lp::operand::Bound a, b;
    if (!lp::operand::bind(contract.a, args.a, args.m, args.k, a) ||
        !lp::operand::bind(contract.b, args.b, args.n, args.k, b)) return false;
    args.a = a.view;
    args.b = b.view;
    return true;
}

inline bool int8_dot_fits(const lp::GemmQContract& contract, std::size_t k) {
    for (const auto scale : {contract.a.scales, contract.b.scales}) {
        if (contract.accumulate == lp::Accumulate::i32) break;
        if (scale.granularity == lp::ScaleGranularity::channel) return true;
        if (scale.granularity == lp::ScaleGranularity::group && k > scale.group_size) k = scale.group_size;
    }
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / (128U * 128U);
    return k <= limit;
}

template <class Body>
cudaError_t launch(lp::GemmQArgs args, lp::GemmQContract contract, cudaStream_t stream, int minimum_image = 0) {
    constexpr std::size_t max_grid = 0x7fffffffU;
    const auto n_tiles = ceil_div(args.n, kTileN);
    const auto m_tiles = ceil_div(args.m, kTileM);
    if (m_tiles > max_grid * kWarpsPerBlock / n_tiles) return cudaErrorInvalidValue;
    if (minimum_image != 0) {
        cudaFuncAttributes attributes{};
        if (const auto error = cudaFuncGetAttributes(&attributes, gemm_kernel<Body>); error != cudaSuccess) return error;
        if (attributes.ptxVersion < minimum_image) return cudaErrorNotSupported;
    }
    const auto blocks = static_cast<unsigned>(ceil_div(m_tiles * n_tiles, kWarpsPerBlock));
    gemm_kernel<Body><<<blocks, kWarpsPerBlock * kWarpSize, 0, stream>>>(args, contract, n_tiles);
    return cudaGetLastError();
}

constexpr lp::MatrixClass native_matrix(const lp::GemmQContract& contract) {
    using lp::MatrixClass;
    using enum lp::Format;
    const auto a = contract.a.format, b = contract.b.format;
    if (a == int8 && b == int8 && contract.accumulate != lp::Accumulate::fp32) return MatrixClass::int8;
    if (contract.accumulate != lp::Accumulate::fp32) return MatrixClass::none;
    if (a == bf16 && b == bf16) return MatrixClass::bf16;
    if (a == fp16 && b == fp16) return MatrixClass::fp16;
    if (a == nvfp4 && b == nvfp4) return MatrixClass::nvfp4;
    if ((a == fp8_e4m3 || a == fp8_e5m2) && (b == fp8_e4m3 || b == fp8_e5m2))
        return a == fp8_e5m2 || b == fp8_e5m2 ? MatrixClass::fp8_e5m2 : MatrixClass::fp8_e4m3;
    return MatrixClass::none;
}

}  // namespace detail

// A hardware capability is independent of the operation binding. In particular,
// the warp NVFP4 instruction is available only in the corresponding 12.x image.
inline cudaError_t gemm_q_device(lp::DeviceCaps& caps) {
    int ordinal = 0, major = 0, minor = 0;
    if (const auto error = cudaGetDevice(&ordinal); error != cudaSuccess) return error;
    if (const auto error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ordinal); error != cudaSuccess) return error;
    if (const auto error = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, ordinal); error != cudaSuccess) return error;
    caps = lp::capabilities(lp::device_for_sm(static_cast<unsigned>(major), static_cast<unsigned>(minor)));
    return cudaSuccess;
}

// Bind an already resolved policy to one stream. No memory is allocated, and
// a different numerical identity requires a different resolution.
inline cudaError_t gemm_q_enqueue(const lp::Resolution<lp::GemmQContract>& resolution, lp::GemmQArgs args,
                                  cudaStream_t stream) {
    using enum lp::Format;
    using detail::launch;
    const auto& contract = resolution.candidate.contract;
    if (!resolution || !lp::valid(contract) || args.k == 0U) return cudaErrorInvalidValue;
    if (args.m == 0U || args.n == 0U) return cudaSuccess;
    if (!detail::bind_args(contract, args)) return cudaErrorInvalidValue;
    if (resolution.body == lp::Body::dequant_bf16) {
        if (contract.accumulate == lp::Accumulate::i32) return cudaErrorNotSupported;
        return launch<detail::HalfTile<bf16, true>>(args, contract, stream);
    }
    if (resolution.body != lp::Body::native) return cudaErrorNotSupported;

    const auto matrix = detail::native_matrix(contract);
    if (matrix == lp::MatrixClass::none || matrix != resolution.candidate.matrix) return cudaErrorNotSupported;
    lp::DeviceCaps caps{};
    if (const auto error = gemm_q_device(caps); error != cudaSuccess) return error;
    if (!caps.supports(matrix)) return cudaErrorNotSupported;
    switch (matrix) {
        case lp::MatrixClass::bf16: return launch<detail::HalfTile<bf16>>(args, contract, stream, 80);
        case lp::MatrixClass::fp16: return launch<detail::HalfTile<fp16>>(args, contract, stream, 80);
        case lp::MatrixClass::fp8_e4m3:
            return launch<detail::Fp8Tile<fp8_e4m3, fp8_e4m3>>(args, contract, stream, 89);
        case lp::MatrixClass::fp8_e5m2:
            if (contract.a.format == fp8_e4m3)
                return launch<detail::Fp8Tile<fp8_e4m3, fp8_e5m2>>(args, contract, stream, 89);
            if (contract.b.format == fp8_e4m3)
                return launch<detail::Fp8Tile<fp8_e5m2, fp8_e4m3>>(args, contract, stream, 89);
            return launch<detail::Fp8Tile<fp8_e5m2, fp8_e5m2>>(args, contract, stream, 89);
        case lp::MatrixClass::nvfp4:
            if (const auto error = arch::native_nvfp4_status(); error != cudaSuccess) return error;
            return launch<detail::Nvfp4Tile>(args, contract, stream);
        case lp::MatrixClass::int8:
            if (!detail::int8_dot_fits(contract, args.k)) return cudaErrorInvalidValue;
            if (contract.accumulate == lp::Accumulate::i32)
                return launch<detail::Int8Tile<true>>(args, contract, stream, 80);
            return launch<detail::Int8Tile<false>>(args, contract, stream, 80);
        default: return cudaErrorNotSupported;
    }
}

}  // namespace strix::cuda::core::lowprec
