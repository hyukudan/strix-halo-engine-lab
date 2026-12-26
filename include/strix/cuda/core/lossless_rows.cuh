#pragma once

#include "strix/weight/formats/bf16_exponent_band.hpp"
#include "strix/weight/formats/fp8_exponent_palette.hpp"

namespace strix::cuda::core {

struct BandRows {
    const std::uint8_t* bytes;
    std::size_t pitch;

    __device__ float product(unsigned row, const float* x, unsigned width) const {
        float sum = 0;
        for (unsigned i = threadIdx.x % 32; i < width; i += 32)
            sum = __fadd_rn(sum, __fmul_rn(at(row, i), x[i]));
        for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
        return sum;
    }

    __device__ float at(unsigned row, unsigned col) const {
        return __uint_as_float(unsigned(weight::bf16_band::decode(bytes + row * pitch, col)) << 16);
    }
};

// One warp per output. Scale and lane order match the 32x32 integer product.
// Raw storage remains available when the escape list would expand a tensor.
struct PaletteRows {
    weight::fp8_palette::View packed;
    const std::uint8_t *raw, *scales;

    __device__ std::uint8_t at(unsigned row, unsigned col) const {
        return raw ? raw[std::size_t(row) * packed.width + col] : packed.decode(row, col);
    }

    __device__ float product(unsigned row, const std::int8_t* x, const float* deltas) const {
        const unsigned groups = packed.width / 32;
        float sum = 0;
        for (unsigned g = threadIdx.x % 32; g < groups; g += 32) {
            int dot = 0;
            for (unsigned j = g * 32; j < g * 32 + 32; ++j) {
                const unsigned c = at(row, j), e = (c >> 3) & 15, m = c & 7;
                const int n = int(e ? (m | 8) << (e - 1) : m);
                dot += (c & 128 ? -n : n) * x[j];
            }
            const unsigned exponent = scales[std::size_t(row / 32) * groups + g];
            const float scale = __uint_as_float((exponent - 9U) << 23);
            sum = __fadd_rn(sum, __fmul_rn(float(dot), __fmul_rn(scale, deltas[g])));
        }
        for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
        return sum;
    }
};

// Single activation vector, contiguous row outputs. Both representations
// keep reductions local to a warp and reconstruct weights in registers.
template<class Matrix, class Input, class Param>
__global__ void lossless_rows(Matrix matrix, unsigned rows, Input x, Param param, float* out) {
    const unsigned row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= rows) return;
    const float y = matrix.product(row, x, param);
    if (!(threadIdx.x % 32)) out[row] = y;
}

}  // namespace strix::cuda::core
