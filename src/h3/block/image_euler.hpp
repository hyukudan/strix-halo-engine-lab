#pragma once
#include "h3/gemm/ref.hpp"

namespace strix::h3::block {
// Pointwise in patch order. Preserve both BF16 boundaries and the reference
// denoised -> derivative sequence, even where cancellation loses bits.
struct ImageEuler {
    float* state;
    float* input;
    const float* head;  // null on initialization
    float sigma, dt;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    void operator()(std::size_t i) const {
        float x = state[i];
        if (head) {
            const float velocity = gemm::bf16_to_f32(gemm::f32_to_bf16(-head[i]));
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            const float den = __fsub_rn(x, __fmul_rn(velocity, sigma));
            const float dd = __fdiv_rn(__fsub_rn(x, den), sigma);
            x = __fadd_rn(x, __fmul_rn(dd, dt));
#else
            const float den = x - velocity * sigma;
            const float dd = (x - den) / sigma;
            x = x + dd * dt;
#endif
            state[i] = x;
        }
        if (input) input[i] = gemm::bf16_to_f32(gemm::f32_to_bf16(x));
    }
};
}  // namespace strix::h3::block
