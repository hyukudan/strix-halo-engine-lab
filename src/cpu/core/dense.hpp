#pragma once

#include "cpu/core/isa.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strix::cpu {

struct Chunk16Dot {
    Isa isa;
    float (*run)(const float* weights, const float* input, std::uint32_t width) noexcept;
    unsigned tile_rows = 1;
    void (*tile)(const float*, const float*, std::uint32_t, float*) noexcept = nullptr;

    void matvec(const float* weights, const float* input, std::uint32_t width,
                float* out, std::size_t outputs) const noexcept {
        std::size_t o = 0;
        if (tile) {
            for (; o + tile_rows <= outputs; o += tile_rows)
                tile(weights + o * width, input, width, out + o);
        }
        for (; o < outputs; ++o) out[o] = run(weights + o * width, input, width);
    }
};

// The kernel may be capped below the host ISA, including for reference comparisons.
Chunk16Dot chunk16_kernel(Isa maximum) noexcept;
Chunk16Dot chunk16_kernel() noexcept;

struct OrderedFma {
    Isa isa;
    void (*matvec)(const float* weights, const float* input, std::size_t width,
                   float* out, std::size_t outputs) noexcept;
    // Eight independent inputs are interleaved as [width][8].
    void (*dot8)(const float* weights, const float* inputs, std::size_t width, float* out) noexcept;
    // Four weight rows by eight positions, returned as [4][8].
    void (*dot8x4)(const float*, const float*, std::size_t, float*) noexcept = nullptr;
};

// Each result has its own ascending-column FMA chain, including on SIMD.
OrderedFma ordered_fma_kernel(bool allow_simd) noexcept;

// Writes an independent output range for all rows. Decode maps one stored coefficient
// to FP32. The caller owns validation, output scheduling and format-specific epilogues.
template<class Decode>
void chunk16_linear(Chunk16Dot dot, std::uint32_t width, std::uint32_t outputs, const float* input,
                    std::size_t rows, float* out, std::size_t begin, std::size_t end, Decode decode) {
    if (begin >= end) return;
    const auto block = std::min<std::size_t>(dot.tile_rows, end - begin);
    std::vector<float> weights(block * width);
    for (std::size_t o = begin; o < end; o += block) {
        const auto count = std::min(block, end - o);
        for (std::size_t j = 0; j < count; ++j)
            for (std::uint32_t i = 0; i < width; ++i)
                weights[j * width + i] = decode(static_cast<std::uint32_t>(o + j), i);
        for (std::size_t r = 0; r < rows; ++r)
            dot.matvec(weights.data(), input + r * width, width, out + r * outputs + o, count);
    }
}

}  // namespace strix::cpu
