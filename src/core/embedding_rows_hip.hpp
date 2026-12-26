#pragma once

#include <hip/hip_runtime.h>

#include "weight_decode.hpp"

namespace strix::core::embedding {

// Unchecked device IDs, one block per destination row. The caller admits the
// table and IDs before launch. The table is F32, BF16 or Q8_0 with a byte pitch.
[[maybe_unused]] static __global__ void embedding_rows_kernel(const std::uint8_t* table, unsigned fmt, std::size_t row_bytes, unsigned hidden, const int* ids, float* out) {
    const unsigned r = blockIdx.x;
    const std::uint8_t* row = table + std::size_t(ids[r]) * row_bytes;
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v;
        if (fmt == 30U) {
            std::uint16_t h;
            __builtin_memcpy(&h, row + 2ULL * i, 2);
            v = weight_decode::bf16_to_float(h);
        } else if (fmt == 0U) {
            __builtin_memcpy(&v, row + 4ULL * i, 4);
        } else {
            const std::uint8_t* b = row + std::size_t(i / 32U) * 34U;
            std::uint16_t h;
            __builtin_memcpy(&h, b, 2);
            const int q = static_cast<signed char>(b[2 + i % 32U]);
            v = float(__builtin_bit_cast(_Float16, h)) * float(q);
        }
        out[std::size_t(r) * hidden + i] = v;
    }
}

// Splice BF16 image embedding rows into an FP32 hidden window.
[[maybe_unused]] static __global__ void __launch_bounds__(256) image_embed_splice_kernel(const std::uint16_t* rows, unsigned hidden,
                                                                                         unsigned win_row0, unsigned count,
                                                                                         std::uint64_t src_row0, float* x) {
    const unsigned local = blockIdx.x;
    if (local >= count) return;
    const std::uint16_t* src = rows + (src_row0 + local) * std::size_t(hidden);
    float* dst = x + std::size_t(win_row0 + local) * hidden;
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x)
        dst[i] = weight_decode::bf16_to_float(src[i]);
}

}  // namespace strix::core::embedding
