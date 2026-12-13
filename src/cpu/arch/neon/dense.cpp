#if defined(__aarch64__) || defined(_M_ARM64)
#include "cpu/arch/neon/f32.hpp"
#include "cpu/core/chunk16_reduce.hpp"
#include "cpu/core/dense_tile.hpp"

#include <cmath>

namespace strix::cpu::detail {
using arch::neon::F32x4;

float chunk16_neon(const float* weights, const float* input, std::uint32_t width) noexcept {
    return chunk16_reduce(weights, input, width, [](const float* w, const float* x, float* products) {
        for (unsigned j = 0; j < 16; j += 4)
            vst1q_f32(products + j, vmulq_f32(vld1q_f32(w + j), vld1q_f32(x + j)));
    });
}

void chunk16_tile_neon(const float* weights, const float* input, std::uint32_t width, float* out) noexcept {
    chunk16_tile<F32x4>(weights, input, width, out);
}

void ordered_matvec_neon(const float* weights, const float* input, std::size_t width, float* out,
                         std::size_t outputs) noexcept {
    std::size_t row = 0;
    for (; row + 4 <= outputs; row += 4)
        ordered_tile<F32x4>(weights + row * width, input, width, out + row);
    for (; row < outputs; ++row) {
        float sum = 0.0F;
        for (std::size_t k = 0; k < width; ++k) sum = std::fma(weights[row * width + k], input[k], sum);
        out[row] = sum;
    }
}

void ordered_dot8_neon(const float* weights, const float* inputs, std::size_t width, float* out) noexcept {
    ordered_batch<F32x4, 1>(weights, inputs, width, out);
}

void ordered_dot8x4_neon(const float* weights, const float* inputs, std::size_t width, float* out) noexcept {
    ordered_batch<F32x4, 4>(weights, inputs, width, out);
}

}  // namespace strix::cpu::detail
#endif
