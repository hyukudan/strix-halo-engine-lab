#pragma once

#include "../common.cuh"
#include "../lowprec/warp_gemm.cuh"
#include "core/row_transforms.hpp"
#include "strix/lowprec/row_weight_plan.hpp"

#include <cuda_fp8.h>

namespace strix::cuda::core::lowprec::detail {

__device__ inline float finish_row_weight(float value, lp::RowWeightEpilogue epilogue, float softcap) {
    if (epilogue == lp::RowWeightEpilogue::bf16_softcap)
        return ::strix::core::row_transforms::bf16_softcap(value, softcap);
    if (epilogue == lp::RowWeightEpilogue::bf16)
        return ::strix::core::row_transforms::bf16_round(value);
    return value;
}

// The short pass reads each compressed weight once per K partition. Keep
// those loads at low L1 retention priority so the activation stays resident.
__device__ __forceinline__ std::uint16_t streaming_row_pair(const std::uint8_t* pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    std::uint16_t value;
    asm("ld.global.L1::evict_first.u16 %0, [%1];" : "=h"(value) : "l"(pair));
    return value;
#else
    return __ldg(reinterpret_cast<const std::uint16_t*>(pair));
#endif
}

inline constexpr unsigned kWideRowTile = 32U;
inline constexpr unsigned kWideRowK = 64U;
inline constexpr unsigned kWideRowWords = (kWideRowK + 16U) / 4U;
inline constexpr unsigned kWideRowThreads = 128U;

// Each thread copies 16 contiguous bytes. Padding gives adjacent rows a
// different four-bank group for the m16n8k32 fragment loads.
using WideRowPanel = std::uint32_t[kWideRowTile][kWideRowWords];

__device__ inline void stage_row_panel(WideRowPanel& panel, const lp::OperandView& view,
    std::size_t row0, std::size_t rows, std::size_t k0, std::size_t width) {
    constexpr unsigned bytes = 16U;
    const unsigned row = threadIdx.x / (kWideRowK / bytes);
    const unsigned col = threadIdx.x % (kWideRowK / bytes) * bytes;
    const auto* base = static_cast<const std::uint8_t*>(view.data);
    const bool live = row0 + row < rows && k0 + col < width;
    const auto* source = live ? base + (row0 + row) * width + k0 + col : base;
    ptx::cp_async16(ptx::smem_addr(&panel[row][col / 4U]), source, live ? bytes : 0U);
}

template <lp::Format Format>
__global__ void row_weight_a8_tiled(const __grid_constant__ lp::GemmQArgs args, unsigned n_tiles,
                                  lp::RowWeightEpilogue epilogue, float softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(Format == lp::Format::int8 || Format == lp::Format::fp8_e4m3);
    constexpr bool fp8 = Format == lp::Format::fp8_e4m3;
    using Acc = std::conditional_t<fp8, float, std::int32_t>;
    // Each CTA owns a 32x32 tile. Two M warps share the same staged weight
    // panel and each warp reuses its A fragment for two N fragments.
    __shared__ __align__(16) WideRowPanel a_panel[2], b_panel[2];
    const auto m0 = std::size_t{blockIdx.x / n_tiles} * kWideRowTile;
    const auto n0 = std::size_t{blockIdx.x % n_tiles} * kWideRowTile;
    const unsigned warp = threadIdx.x / kWarpSize;
    const unsigned lane = threadIdx.x % kWarpSize;
    const WarpTile tile{(warp / 2U) * kTileM, (warp % 2U) * 2U * kTileN, lane / 4U, lane % 4U};
    Acc dot[2][4]{};
    const auto stage = [&](unsigned buffer, std::size_t k0) {
        stage_row_panel(a_panel[buffer], args.a, m0, args.m, k0, args.k);
        stage_row_panel(b_panel[buffer], args.b, n0, args.n, k0, args.k);
        ptx::cp_async_commit();
    };
    cuda_core::pdl_wait();
    cuda_core::pdl_trigger();
    unsigned buffer = 0U;
    stage(buffer, 0U);
    for (std::size_t k0 = 0U; k0 < args.k; k0 += kWideRowK) {
        const bool next = args.k - k0 > kWideRowK;
        if (next) {
            stage(buffer ^ 1U, k0 + kWideRowK);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0U; k < kWideRowK; k += 32U) {
            if (k >= args.k - k0) break;
            std::uint32_t a[4];
            tile.activation<4U>(a, [&](std::size_t row, unsigned j) { return a_panel[buffer][row][(k + j) / 4U]; });
#pragma unroll
            for (unsigned i = 0U; i < 2U; ++i) {
                auto output_tile = tile;
                output_tile.n += i * kTileN;
                std::uint32_t b[2];
                output_tile.weights<4U>(b, [&](std::size_t col, unsigned j) {
                    return b_panel[buffer][col][(k + j) / 4U];
                });
                if constexpr (fp8) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
                    mma_fp8<false, false, true>(dot[i], a, b[0], b[1]);
#else
                    mma_fp8(dot[i], a, b[0], b[1]);
#endif
                } else {
                    ptx::mma_s8_accumulate(a, b[0], b[1], dot[i]);
                }
            }
        }
        // Every warp must have finished its reads before this buffer can be refilled.
        __syncthreads();
        buffer ^= 1U;
    }
#pragma unroll
    for (unsigned i = 0U; i < 2U; ++i) {
#pragma unroll
        for (unsigned slot = 0U; slot < 4U; ++slot) {
            const auto m = m0 + tile.m + tile.m_offset(slot);
            const auto n = n0 + tile.n + i * kTileN + tile.n_offset(slot);
            if (m >= args.m || n >= args.n) continue;
            const float scale = __fmul_rn(static_cast<const float*>(args.a.scales)[m],
                                         static_cast<const float*>(args.b.scales)[n]);
            const float value = [&] {
                if constexpr (fp8) return dot[i][slot];
                else return __int2float_rn(dot[i][slot]);
            }();
            auto* row = reinterpret_cast<float*>(static_cast<std::uint8_t*>(args.output.data) +
                                                  m * args.output.row_stride_bytes);
            row[n] = finish_row_weight(__fmaf_rn(value, scale, 0.0F), epilogue, softcap);
        }
    }
#else
    (void)args;
    (void)n_tiles;
    (void)epilogue;
    (void)softcap;
    __trap();
#endif
}

} // namespace strix::cuda::core::lowprec::detail
