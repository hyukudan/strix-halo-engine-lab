#pragma once
// K16-panel schedule of the shared FP16 tile family.
#include "core/f16_panel.hpp"
#include "core/lds_barrier.hpp"
#include "strix/hip/legacy_intrinsics.hpp"

#if defined(__HIPCC__)
namespace strix::core::f16_tile_gemm::panel {

template <bool Pipeline>
__device__ __forceinline__ Half16 fragment(const _Float16* data, unsigned row) {
    if constexpr (!Pipeline) return *reinterpret_cast<const Half16*>(data + row * 16U);
    struct Pair { Vec4 a, b; };
    const Pair v{*reinterpret_cast<const Vec4*>(data + lds_offset<true>(row, 0)),
                 *reinterpret_cast<const Vec4*>(data + lds_offset<true>(row, 1))};
    return __builtin_bit_cast(Half16, v);
}

// GEMM: out[r][n] (=|+=) scale[n] * sum_k A[r][k] * W[n][k]. A: FP16 panels [K/16][rows][16];
// W: FP16 panels [N/16][K/16][16][16]. 128 rows x 256 outputs per workgroup of 8 waves, K32 LDS
// double buffering; every output is one increasing K16 WMMA chain from +0 (row-count invariant).
// Requires K % 32 == 0. Epilogue: v = acc * scale[n] (+ bias[n]); out = v or out + v.
// Split: A is hi + lo planes (lo at x + rows * stride); two independent ascending chains merge at the store.
template <bool Accumulate, bool Split, bool Pipeline>
__global__ __launch_bounds__(256) void gemm_kernel(const _Float16* weights, const _Float16* x, unsigned rows,
                                                   unsigned outputs, unsigned stride, const float* scale,
                                                   const float* bias, float* out) {
    // per wave 64 rows x (16 * JN) outputs; the split form keeps a second (lo) accumulator set
    constexpr unsigned JN = Split ? 2 : 4;
    constexpr unsigned WavesN = 4, threads = 256, tile_m = 128, tile_n = 16 * JN * WavesN;
    constexpr unsigned a_loads = tile_m * 32 / 8 / threads, b_loads = tile_n * 32 / 8 / threads;
    constexpr unsigned planes = Split ? 2 : 1;
    alignas(32) __shared__ _Float16 la[2][planes][2][tile_m * 16], lb[2][2][tile_n * 16];
    const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned m_tile = blockIdx.y * tile_m, n_tile = blockIdx.x * tile_n;
    const unsigned wm = (wave / WavesN) * 64, wn = (wave % WavesN) * 16 * JN;
    const unsigned k16s = stride / 16, n16s = (outputs + 15U) / 16U;
    const std::size_t plane = std::size_t(rows) * stride;
    Vec4 ra[planes][a_loads], rb[b_loads];
    auto fetch = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < a_loads; ++i) {
            const unsigned v = tid + i * threads, h = v / (tile_m * 2), row = (v / 2) % tile_m, part = v % 2;
            const unsigned r = m_tile + row;
#pragma unroll
            for (unsigned pl = 0; pl < planes; ++pl)
                ra[pl][i] = r < rows ? *reinterpret_cast<const Vec4*>(x + pl * plane + (std::size_t(k0 / 16 + h) * rows + r) * 16 + part * 8)
                                     : Vec4{};
        }
#pragma unroll
        for (unsigned i = 0; i < b_loads; ++i) {
            const unsigned v = tid + i * threads, h = v / (tile_n * 2), n = (v / 2) % tile_n, part = v % 2;
            const unsigned j = (n_tile + n) / 16;
            rb[i] = j < n16s ? *reinterpret_cast<const Vec4*>(weights + (std::size_t(j) * k16s + k0 / 16 + h) * 256 + (n % 16) * 16 + part * 8)
                             : Vec4{};
        }
    };
    auto store = [&](unsigned slot) {
#pragma unroll
        for (unsigned i = 0; i < a_loads; ++i) {
            const unsigned v = tid + i * threads, h = v / (tile_m * 2), row = (v / 2) % tile_m, part = v % 2;
#pragma unroll
            for (unsigned pl = 0; pl < planes; ++pl) *reinterpret_cast<Vec4*>(&la[slot][pl][h][lds_offset<Pipeline>(row, part)]) = ra[pl][i];
        }
#pragma unroll
        for (unsigned i = 0; i < b_loads; ++i) {
            const unsigned v = tid + i * threads, h = v / (tile_n * 2), n = (v / 2) % tile_n, part = v % 2;
            *reinterpret_cast<Vec4*>(&lb[slot][h][lds_offset<Pipeline>(n, part)]) = rb[i];
        }
    };
    Float8 c[4][JN]{};
    Float8 cl[Split ? 4 : 1][Split ? JN : 1]{};
    fetch(0);
    store(0);
    if constexpr (Pipeline) core::lds_barrier(); else __syncthreads();
    for (unsigned k0 = 0; k0 < stride; k0 += 32) {
        const unsigned slot = (k0 / 32) % 2;
        if (k0 + 32 < stride) fetch(k0 + 32);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            Half16 b[JN];
#pragma unroll
            for (unsigned j = 0; j < JN; ++j)
                b[j] = fragment<Pipeline>(lb[slot][h], wn + j * 16 + lane % 16);
            const auto update = [&](unsigned pl, auto& sums) {
                // Keep both A reads ahead of the first WMMA. Pairing rows
                // leaves room for the prefetched next stage and both sums.
#pragma unroll
                for (unsigned base = 0; base < 4; base += Pipeline ? 2 : 4) {
                    constexpr unsigned batch = Pipeline ? 2 : 4;
                    Half16 a[batch];
#pragma unroll
                    for (unsigned i = 0; i < batch; ++i)
                        a[i] = fragment<Pipeline>(la[slot][pl][h], wm + (base + i) * 16 + lane % 16);
                    if constexpr (Pipeline) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (unsigned i = 0; i < batch; ++i)
#pragma unroll
                        for (unsigned j = 0; j < JN; ++j)
                            sums[base + i][j] = STRIX_HIP_WMMA_F16(a[i], b[j], sums[base + i][j]);
                }
            };
            update(0, c);
            if constexpr (Split) update(1, cl);
            if constexpr (Pipeline) __builtin_amdgcn_sched_barrier(0);
        }
        if (k0 + 32 < stride) store(slot ^ 1U);
        if constexpr (Pipeline) core::lds_barrier(); else __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned j = 0; j < JN; ++j)
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const unsigned r = m_tile + wm + i * 16 + 2 * e + lane / 16, n = n_tile + wn + j * 16 + lane % 16;
                if (r < rows && n < outputs) {
                    float acc = c[i][j][e];
                    if constexpr (Split) acc = acc + cl[i][j][e] * (1.0F / kLoScale);
                    float v = acc * scale[n];
                    if (bias) v = v + bias[n];
                    float* o = out + std::size_t(r) * outputs + n;
                    if (Accumulate) *o = *o + v;
                    else *o = v;
                }
            }
}


}  // namespace strix::core::f16_tile_gemm::panel
#endif
