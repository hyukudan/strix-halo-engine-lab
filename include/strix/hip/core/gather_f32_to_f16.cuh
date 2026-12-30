#pragma once

#include <cstddef>
#include <hip/hip_runtime.h>

namespace strix::hip::core {

// One flat block per sorted slot. Three full passes over two wave32s.
// The caller supplies 16-byte aligned input and 8-byte aligned output.
static __global__ void gather_f32_to_f16_768(const float *__restrict__ x,
                                            const unsigned *__restrict__ sorted_tok,
                                            _Float16 *__restrict__ dst) {
    using Half4 = _Float16 __attribute__((ext_vector_type(4)));
    const unsigned slot = blockIdx.x;
    const float *src = x + std::size_t(sorted_tok[slot]) * 768U;
    _Float16 *out = dst + std::size_t(slot) * 768U;
#pragma unroll
    for (unsigned i = 0; i < 3U; ++i) {
        const unsigned c = (threadIdx.x + i * 64U) * 4U;
        const float4 v = *reinterpret_cast<const float4 *>(src + c);
        const Half4 halves{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                           static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        const auto packed = __builtin_bit_cast(uint2, halves);
        __builtin_memcpy(__builtin_assume_aligned(out + c, 8), &packed, sizeof(packed));
    }
}

} // namespace strix::hip::core
