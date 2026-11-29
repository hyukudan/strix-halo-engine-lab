#pragma once
#include <cstdint>
namespace strix::core::bf16_wmma_rows {
// Dense BF16 WMMA, row-major x[M,K], w[N,K], y[M,N]. FP32 accumulation.
// Wave32 64 x 64 output tiles, ascending K16 FP32 accumulators and BF16 RNE output.
void dense_bf16(const std::uint16_t* x, const std::uint16_t* w, std::uint32_t m,
                std::uint32_t n, std::uint32_t k, std::uint16_t* y, void* stream);
}
