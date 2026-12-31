#pragma once

// HIP expansion of MXFP8 rows into F16 tiles. The block contract and the
// host/device codec stay in the SDK-free mxfp8_quant.hpp.
#include "mxfp8_quant.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::mxfp8_quant {

// A mixed-precision FMA with a +0 addend can erase the sign of a zero product.
// Carry the original sign through the final bit store even under that lowering.
template <class Half>
__global__ __launch_bounds__(256) void unpack_rows_f16(
    const std::uint8_t* __restrict__ src, unsigned width, std::uint16_t* __restrict__ dst) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const auto* __restrict__ row = src + std::size_t{blockIdx.y} * (width + width / kBlock);
    const std::uint8_t code = row[col];
    const float value = weight::scalar_float::e4m3(code) * weight::scalar_float::e8m0(row[width + col / kBlock]);
    const auto bits = __builtin_bit_cast(std::uint16_t, static_cast<Half>(value));
    dst[std::size_t{blockIdx.y} * width + col] = static_cast<std::uint16_t>(bits | ((code & 0x80U) << 8U));
}

}  // namespace strix::core::mxfp8_quant
