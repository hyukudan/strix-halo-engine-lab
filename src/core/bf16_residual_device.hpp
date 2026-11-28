#pragma once

#include <cstddef>
#include <cstdint>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::core {

static __global__ void __launch_bounds__(256) add_bf16_gated_residual_kernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ g, std::uint32_t rows, std::uint32_t n) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(rows) * n) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / n), c = static_cast<std::uint32_t>(i % n);
    x[i] = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(x[i]) + numeric::bf16_bits::bf16_to_float(o[i]) * numeric::bf16_bits::bf16_to_float(g[static_cast<std::size_t>(mod_row[r]) * n + c]));
}

static __global__ void __launch_bounds__(256) add_bf16_residual_kernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o, std::uint64_t n) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(o[i]) + numeric::bf16_bits::bf16_to_float(x[i]));
}

}  // namespace strix::core
