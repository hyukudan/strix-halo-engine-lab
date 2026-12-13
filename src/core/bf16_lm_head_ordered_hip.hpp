#pragma once

// Ordered FP32 policy for an indexed BF16 head. Eight lanes own the
// eight independent FMA chains of a column. Reuse each weight across the
// proposal rows. The final additions have the scalar policy's fixed tree.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::head {

template <unsigned Rows, class Index>
__global__ __launch_bounds__(128) void ordered_bf16_rows_kernel(
    Index index, unsigned columns, unsigned width, const float* __restrict__ hidden,
    unsigned rows, float* __restrict__ logits) {
    const unsigned column = (blockIdx.x * blockDim.x + threadIdx.x) / 8U;
    if (column >= columns) return;
    const auto* weight = index(column);
    if (!weight) return;
    const unsigned lane = threadIdx.x % 8U;
    const unsigned base = blockIdx.y * Rows;
    const auto* h = hidden + std::size_t{base} * width;
    float sum[Rows]{};
#pragma unroll 4
    for (unsigned j = lane; j < width; j += 8U) {
        const float w = __uint_as_float(static_cast<unsigned>(weight[j]) << 16U);
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const unsigned at = base + r < rows ? r : 0U;
            sum[r] = __builtin_fmaf(w, h[at * width + j], sum[r]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        float v = sum[r];
        v += __shfl_xor(v, 1, 8);
        v += __shfl_xor(v, 2, 8);
        v += __shfl_xor(v, 4, 8);
        if (!lane && base + r < rows) logits[std::size_t{base + r} * columns + column] = v;
    }
}

template <class Index>
inline hipError_t ordered_bf16_rows(Index index, unsigned columns, unsigned width, const float* hidden,
                                    unsigned rows, float* logits, hipStream_t stream) {
    if (!columns || !width || width % 8U || !rows || !logits || !hidden) return hipErrorInvalidValue;
    constexpr unsigned tile = 8U;
    ordered_bf16_rows_kernel<tile><<<dim3((columns + 15U) / 16U, (rows + tile - 1U) / tile), 128, 0, stream>>>(
        index, columns, width, hidden, rows, logits);
    return hipGetLastError();
}
}  // namespace strix::core::head
