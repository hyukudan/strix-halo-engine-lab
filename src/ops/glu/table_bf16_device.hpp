#pragma once

#include <cstddef>
#include <cstdint>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::ops::glu {

static __global__ void __launch_bounds__(256) swiglu_bf16_table_kernel(const std::uint16_t* __restrict__ f1, std::uint32_t rows, std::uint32_t ffn,
    const std::uint16_t* __restrict__ silu, std::uint16_t* __restrict__ out) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(rows) * ffn) return;
    const std::uint64_t r = i / ffn, c = i % ffn;
    const std::uint16_t g = f1[r * 2U * ffn + c], u = f1[r * 2U * ffn + ffn + c];
    out[i] = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(silu[g]) * numeric::bf16_bits::bf16_to_float(u));
}

}  // namespace strix::ops::glu
