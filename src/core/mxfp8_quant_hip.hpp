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
__global__ void unpack_rows_f16(const std::uint8_t* src, unsigned width, std::uint16_t* dst) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const auto* row = src + std::size_t{blockIdx.y} * (width + width / kBlock);
    const auto bits = __builtin_bit_cast(std::uint16_t, static_cast<Half>(decode(row, width, col)));
    dst[std::size_t{blockIdx.y} * width + col] = static_cast<std::uint16_t>(bits | ((row[col] & 0x80U) << 8U));
}

}  // namespace strix::core::mxfp8_quant
