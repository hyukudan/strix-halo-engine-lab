#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include "strix/numeric/bf16_bits.hpp"
#include "../../core/iu4_onfly.hpp"

namespace strix::hip::core {

// Coalesced Q8_0 SoA -> BF16 dequant: preserves the 1-thread-per-block launch contract
// (grid = ceil(n_blocks / blockDim.x)), cooperatively processing 32 blocks per 32-lane
// sub-warp with coalesced uint2 (8B) loads and uint4 (16B) stores (4 iterations of 8 blocks).
[[maybe_unused]] static __global__ void dequant_q8_0_soa_to_bf16_kernel(const std::int8_t *__restrict__ codes,
                                                const std::uint16_t *__restrict__ scales,
                                                std::uint16_t *__restrict__ dst,
                                                size_t n_blocks) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(codes) & 7U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U);
    if ((blockDim.x & 31U) == 0U && aligned) {
        const unsigned lane = threadIdx.x & 31U;
        const size_t wave_base = size_t(blockIdx.x) * blockDim.x + size_t(threadIdx.x & ~31U);
        if (wave_base >= n_blocks) return;

        // Load and decode each block's FP16 scale once per 32-lane group (coalesced 64B load).
        const float d_mine = (wave_base + lane < n_blocks)
            ? strix::core::onfly::f16_bits_to_f32(scales[wave_base + lane])
            : 0.0f;

        const uint2 *__restrict__ codes_v = reinterpret_cast<const uint2 *>(codes);
        uint4 *__restrict__ dst_v = reinterpret_cast<uint4 *>(dst);

#pragma unroll
        for (unsigned iter = 0; iter < 4U; ++iter) {
            const unsigned blk_off = iter * 8U + (lane >> 2U);
            const float d = __shfl(d_mine, static_cast<int>(blk_off), 32);
            const size_t b = wave_base + blk_off;
            if (b < n_blocks) {
                const size_t chunk = (wave_base + size_t(iter) * 8U) * 4U + lane;
                const uint2 cv = codes_v[chunk];
                auto pack2 = [d](std::int8_t q0, std::int8_t q1) -> std::uint32_t {
                    const std::uint16_t b0 = strix::numeric::bf16_bits::rne(__float_as_uint(d * float(q0)));
                    const std::uint16_t b1 = strix::numeric::bf16_bits::rne(__float_as_uint(d * float(q1)));
                    return std::uint32_t(b0) | (std::uint32_t(b1) << 16U);
                };
                dst_v[chunk] = make_uint4(
                    pack2(static_cast<std::int8_t>(cv.x), static_cast<std::int8_t>(cv.x >> 8U)),
                    pack2(static_cast<std::int8_t>(cv.x >> 16U), static_cast<std::int8_t>(cv.x >> 24U)),
                    pack2(static_cast<std::int8_t>(cv.y), static_cast<std::int8_t>(cv.y >> 8U)),
                    pack2(static_cast<std::int8_t>(cv.y >> 16U), static_cast<std::int8_t>(cv.y >> 24U)));
            }
        }
        return;
    }

    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float d = strix::core::onfly::f16_bits_to_f32(scales[b]);
    const std::int8_t *__restrict__ c = codes + b * 32U;
    std::uint16_t *__restrict__ o = dst + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        o[j] = strix::numeric::bf16_bits::rne(__float_as_uint(d * float(c[j])));
}

}  // namespace strix::hip::core
