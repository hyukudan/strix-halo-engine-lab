#pragma once

#include <strix/moe/w2_pair_packed.cuh>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <strix/core/moe_wave32_gemv.cuh>

namespace strix::moe {
__device__ __forceinline__ void packed_down(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids) {
    // Device-selected expert per slot. Keep the compact path's reduction tree.
    constexpr unsigned lanes = 32;
    const unsigned slot = blockIdx.y;
    x += std::size_t(slot) * mid;
    __shared__ unsigned live_pairs[128];
    const unsigned blocks = unsigned(mid / 32);
    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) {
        live_pairs[b] = w2_pair_mask<1>(x + b*32, mid);
    }
    __syncthreads();
    const unsigned lane_id = threadIdx.x / 32;
    const unsigned row = blockIdx.x * 32 + threadIdx.x % 32;
    const auto base = std::size_t(ids[slot]) * blocks;
    float acc = 0.f;
    for (unsigned b = lane_id; b < blocks; b += lanes) {
        const unsigned mask = live_pairs[b];
        if (!mask) continue;
        const auto* pair = codes + (base + b) * 16 * width + row;
        const auto scale = exps[(base + b) * width + row];
        std::uint8_t block[17];
        block[0] = scale;
        w2_pair_detail::load_pairs(block + 1, pair, width, mask);
        acc += ::strix::core::moe_wave32::b17_dot32(block, x + b*32);
    }
    w2_pair_detail::store_partial<lanes>(acc, y + std::size_t(slot)*width + blockIdx.x*32);
}
} // namespace strix::moe
#endif
