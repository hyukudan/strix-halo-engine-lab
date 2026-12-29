#pragma once

#ifdef __HIPCC__
#include "strix/core/iu4_retile.cuh"

namespace strix::core::iu4_retile {

// Sparse policy for direct_k4096<8>. One producer per eight consecutive
// columns, shared by all eight output waves. Transpose for lane-linear reads.
struct SparseK4096 {
    float x[16][8][32];
    unsigned live[16][32];

    __device__ void stage(const float *input) {
#pragma unroll
        for (unsigned half_tile = 0; half_tile < 2; ++half_tile) {
            const unsigned i = threadIdx.x + half_tile * 256U;
            const unsigned slot = (i / 128U) * 4U + i % 4U;
            const unsigned lane = (i / 4U) % 32U;
            const auto *v = reinterpret_cast<const float4 *>(input) + i * 2U;
            const float4 a = __ldg(v);
            const float4 b = __ldg(v + 1);
            x[slot][0][lane] = a.x;
            x[slot][1][lane] = a.y;
            x[slot][2][lane] = a.z;
            x[slot][3][lane] = a.w;
            x[slot][4][lane] = b.x;
            x[slot][5][lane] = b.y;
            x[slot][6][lane] = b.z;
            x[slot][7][lane] = b.w;
            live[slot][lane] = a.x != 0.f || a.y != 0.f || a.z != 0.f || a.w != 0.f ||
                               b.x != 0.f || b.y != 0.f || b.z != 0.f || b.w != 0.f;
        }
    }

    __device__ float dot(const uint4 *codes, unsigned step, unsigned lane) const {
        const auto *words = reinterpret_cast<const std::uint32_t *>(codes + step * 32U);
        float g = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned slot = step * 4U + j;
            if (!live[slot][lane]) continue;
            float4 a, b;
            iu4_gdp6::decode_i4x8(__ldg(words + j), a, b);
            const auto &v = x[slot];
            g += iu4_gdp6::dot_f4_f4(a, float4{v[0][lane], v[1][lane], v[2][lane], v[3][lane]})
               + iu4_gdp6::dot_f4_f4(b, float4{v[4][lane], v[5][lane], v[6][lane], v[7][lane]});
        }
        return g;
    }
};

} // namespace strix::core::iu4_retile
#endif
