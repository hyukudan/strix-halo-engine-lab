#pragma once

#ifdef __HIPCC__
#include <type_traits>
#include "strix/hip/core/iu4_k4096_col_sparse.cuh"
#include "strix/hip/core/iu4_k4096_sparse.cuh"

namespace strix::core::iu4_retile {

// Unclamped BM=1 or 2, one Wave32 per output row. Each lane loads two of the
// row's 64 scales. Adjacent consumers read the same source lane per step.
template<unsigned Waves, bool Sparse = false, unsigned BM = 1, unsigned K = 4096U>
__global__ void direct_k4096(Projection p, const float *__restrict__ x) {
    static_assert(Waves == 2 || Waves == 8);
    static_assert(K == 4096U || K == 2048U);
    constexpr unsigned Steps = K / 1024U;
    constexpr unsigned PackedPerRow = K / 32U;
    constexpr unsigned ScalesPerRow = K / 64U;
    const unsigned row = blockIdx.x * Waves + threadIdx.x / 32U;
    static_assert(!Sparse || (Waves == 8 && K == 4096U));
    static_assert(BM == 1 || (BM == 2 && Waves == 8 && !Sparse));
    using DenseTile = float[Waves == 8 ? Steps * BM : 1][32][32];
    using Tile = std::conditional_t<Sparse, SparseK4096, DenseTile>;
    __shared__ Tile tile;
    if constexpr (Sparse) {
        tile.stage(x);
        __syncthreads();
    } else if constexpr (Waves == 8) {
        // All 256 threads produce one float4 per step, including inactive row waves.
        const unsigned dst = threadIdx.x / 8U;
        const unsigned c = (threadIdx.x % 8U) * 4U;
#pragma unroll
        for (unsigned step = 0; step < Steps * BM; ++step) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(x) + step * 256U + threadIdx.x);
            tile[step][c][dst] = v.x;
            tile[step][c + 1U][dst] = v.y;
            tile[step][c + 2U][dst] = v.z;
            tile[step][c + 3U][dst] = v.w;
        }
        __syncthreads();
    }
    if (row >= p.rows) return;
    const unsigned lane = threadIdx.x & 31U;
    const auto *packed = reinterpret_cast<const uint4 *>(p.weights);
    const auto *codes = packed + size_t(row) * PackedPerRow + lane;
    const auto *scales = reinterpret_cast<const std::uint16_t *>(packed + size_t(p.rows) * PackedPerRow)
                       + size_t(row) * ScalesPerRow + lane;
    uint4 current{};
    if constexpr (!Sparse) current = iu4_gdp6::load_codes<true>(codes);
    const float lo = numeric::f16_bits::f16_bits_to_f32(__ldg(scales));
    const float hi = (ScalesPerRow > 32U) ? numeric::f16_bits::f16_bits_to_f32(__ldg(scales + 32U)) : 0.f;
    float sum[BM]{};
// Limit live LDS reads for two rows.
#pragma unroll (BM == 1 ? 4 : 2)
    for (unsigned step = 0; step < Steps; ++step) {
        const int src = int((lane >> 1U) + (step & 1U) * 16U);
        const float d = __shfl(step < 2U ? lo : hi, src, 32);
        float g[BM]{};
        if constexpr (Sparse) {
            g[0] = tile.dot(codes, step, lane);
        } else {
            const uint4 w = current;
            if (step + 1U < Steps) current = iu4_gdp6::load_codes<true>(codes + (step + 1U) * 32U);
            auto activation = [&](unsigned m, unsigned offset) {
                if constexpr (Waves == 8) {
                    const unsigned c = offset * 4U;
                    const auto &t = tile[m * Steps + step];
                    return float4{t[c][lane], t[c + 1U][lane],
                                  t[c + 2U][lane], t[c + 3U][lane]};
                } else {
                    return __ldg(reinterpret_cast<const float4 *>(x) + (lane + step * 32U) * 8U + offset);
                }
            };
            auto word = [&](std::uint32_t bits, unsigned offset) {
                float4 wa, wb;
                iu4_gdp6::decode_i4x8(bits, wa, wb);
                // Reuse each decoded word across contiguous activation rows.
#pragma unroll
                for (unsigned m = 0; m < BM; ++m)
                    g[m] += iu4_gdp6::dot_f4_f4(wa, activation(m, offset))
                          + iu4_gdp6::dot_f4_f4(wb, activation(m, offset + 1U));
            };
            word(w.x, 0U);
            word(w.y, 2U);
            word(w.z, 4U);
            word(w.w, 6U);
        }
#pragma unroll
        for (unsigned m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        const float v = act_q8_1::warp_sum32(sum[m]);
        if (lane == 0) p.output[m * p.rows + row] = v;
    }
}

enum class K4096Mode { off, two, eight, sparse, column };

inline constexpr bool supports_direct_k4096(K4096Mode mode, unsigned tokens, unsigned k = 4096U) {
    if (k == 2048U) {
        return (tokens == 1U && (mode == K4096Mode::two || mode == K4096Mode::eight)) ||
               (tokens == 2U && mode == K4096Mode::eight);
    }
    if (k != 4096U) return false;
    return (tokens == 1U && mode != K4096Mode::off) ||
           (tokens == 2U && mode == K4096Mode::eight);
}

inline void launch_direct_k4096(hipStream_t stream, const float *x, Projection p,
                                K4096Mode mode, unsigned tokens = 1U, unsigned k = 4096U) {
    if (k == 2048U) {
        if (tokens == 2U && mode == K4096Mode::eight)
            direct_k4096<8, false, 2, 2048U><<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, x);
        else if (mode == K4096Mode::eight)
            direct_k4096<8, false, 1, 2048U><<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, x);
        else
            direct_k4096<2, false, 1, 2048U><<<(p.rows + 1U) / 2U, 64, 0, stream>>>(p, x);
        return;
    }
    if (tokens == 2U && mode == K4096Mode::eight)
        direct_k4096<8, false, 2><<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, x);
    else if (mode == K4096Mode::column)
        col::launch(stream, p.weights, x, p.output, p.rows);
    else if (mode == K4096Mode::sparse)
        direct_k4096<8, true><<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, x);
    else if (mode == K4096Mode::eight)
        direct_k4096<8><<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, x);
    else
        direct_k4096<2><<<(p.rows + 1U) / 2U, 64, 0, stream>>>(p, x);
}

} // namespace strix::core::iu4_retile
#endif
