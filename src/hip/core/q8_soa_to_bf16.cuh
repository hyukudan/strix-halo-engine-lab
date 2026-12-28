#pragma once

#include <hip/hip_runtime.h>
#include "strix/numeric/bf16_bits.hpp"
#include "../../core/iu4_onfly.hpp"

namespace strix::hip::core {

// One lane per 32 signed codes and separate FP16 scale.
[[maybe_unused]] static __global__ void dequant_q8_0_soa_to_bf16_kernel(const std::int8_t *__restrict__ codes,
                                                const std::uint16_t *__restrict__ scales,
                                                std::uint16_t *__restrict__ dst,
                                                size_t n_blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float d = strix::core::onfly::f16_bits_to_f32(scales[b]);
    const std::int8_t *c = codes + b * 32U;
    std::uint16_t *o = dst + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        o[j] = strix::numeric::bf16_bits::rne(__float_as_uint(d * float(c[j])));
}

}  // namespace strix::hip::core
