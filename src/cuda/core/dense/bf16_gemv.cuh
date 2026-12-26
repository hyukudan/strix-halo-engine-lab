#pragma once

#include "../common.cuh"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::cuda_core {

struct GemvStore {
    struct assign {
        __device__ void operator()(float& dst, float v) const { dst = v; }
    };
    struct add {
        __device__ void operator()(float& dst, float v) const { dst += v; }
    };
    struct relu2 {
        __device__ void operator()(float& dst, float v) const {
            const float r = v > 0.0f ? v : 0.0f;
            dst = r * r;
        }
    };
};

// Single-token FMA schedule. The multi-row MMA path has a different reduction order.
// Launch four warps per block. Vec8 requires 16-byte aligned inputs and K divisible by 8.
template <bool Vec8, class Weight, class Store>
__global__ void bf16_gemv_kernel(const Weight* __restrict__ weight, const float* __restrict__ x,
                                 float* __restrict__ y, unsigned rows, unsigned k, Store store) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned row = blockIdx.x * 4U + (threadIdx.x >> 5U);
    if (row >= rows) return;
    const Weight* w = weight + static_cast<std::size_t>(row) * k;
    float sum = 0.0f;
    if constexpr (Vec8) {
        const auto* packed = reinterpret_cast<const uint4*>(w);
        const auto* input = reinterpret_cast<const float4*>(x);
        for (unsigned j = lane; j < (k >> 3U); j += 32U) {
            const uint4 q = __ldg(packed + j);
            const float4 a = input[2U * j];
            const float4 b = input[2U * j + 1U];
            const unsigned words[] = {q.x, q.y, q.z, q.w};
            const float values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 pair;
                if constexpr (std::is_same_v<Weight, std::uint16_t>) {
                    pair = make_float2(bf16_lo(words[i]), bf16_hi(words[i]));
                } else {
                    static_assert(std::is_same_v<Weight, __nv_bfloat16>);
                    pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
                }
                sum = fmaf(pair.x, values[2 * i], sum);
                sum = fmaf(pair.y, values[2 * i + 1], sum);
            }
        }
    } else {
        static_assert(std::is_same_v<Weight, __nv_bfloat16>);
        for (unsigned i = lane; i < k; i += 32U)
            sum = fmaf(__bfloat162float(w[i]), x[i], sum);
    }
    sum = warp_sum_xor(sum);
    if (lane == 0U) store(y[row], sum);
}

}  // namespace strix::cuda_core
