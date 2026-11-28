#pragma once

#include <hip/hip_runtime.h>

#include "strix/hip/legacy_intrinsics.hpp"
#include "core/integer_operand.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::lowprec::hip_backend::rdna_wmma {

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Int8 = int __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

inline constexpr unsigned kTile = 16U, kWave = 32U;

// The operand supplies packed K16 fragments and one scale per output row and
// group. Tile coordinates and the signed integer instruction are shared by the
// two schedules. Decode reads directly; prefill shares fragments through LDS.
template <int Bits, class Operand>
__device__ __forceinline__ auto fragment(const Operand& operand, unsigned row, unsigned limit,
                                        unsigned k, unsigned count) {
    using Fragment = std::conditional_t<Bits == 4, Int2, Int4>;
    Fragment value{};
    if (row < limit) operand.template load<Bits>(row, k, count, &value);
    return value;
}

template <unsigned WavesM, unsigned WavesN, unsigned Tiles>
struct Schedule {
    static constexpr unsigned waves_m = WavesM, waves_n = WavesN, tiles = Tiles;
    static constexpr unsigned rows = kTile * WavesM * Tiles, columns = kTile * WavesN * Tiles;
    static constexpr unsigned threads = kWave * WavesM * WavesN;
    static constexpr bool staged = WavesM * WavesN > 1U;
};

using Decode = Schedule<1U, 1U, 1U>;
using Prefill = Schedule<2U, 2U, 2U>;
static_assert(Prefill::rows + Prefill::columns == Prefill::threads);

template <int Bits, class Plan, bool Raw, class Args>
__global__ __launch_bounds__(Plan::threads) void gemm(Args p) {
    using Fragment = std::conditional_t<Bits == 4, Int2, Int4>;
    constexpr unsigned tiles = Plan::tiles;
    __shared__ Fragment stage[Plan::staged ? Plan::rows + Plan::columns : 1U];

    const unsigned tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const unsigned lane_column = lane % kTile, lane_row = lane / kTile;
    const unsigned wave_row = (wave / Plan::waves_n) * tiles * kTile;
    const unsigned wave_column = (wave % Plan::waves_n) * tiles * kTile;
    const unsigned block_row = blockIdx.y * Plan::rows, block_column = blockIdx.x * Plan::columns;
    using Accumulator = std::conditional_t<Raw, Int8, Float8>;
    Accumulator total[tiles][tiles]{};

    for (unsigned first = 0U; first < p.inner;) {
        const unsigned end = Raw ? p.inner : p.group_end(first);
        Int8 sums[tiles][tiles]{};
        for (unsigned k = first; k < end;) {
            const unsigned count = end - k < kTile ? end - k : kTile;
            Fragment a[tiles], b[tiles];
            if constexpr (Plan::staged) {
                if (tid < Plan::rows)
                    stage[tid] = fragment<Bits>(p.a, block_row + tid, p.rows, k, count);
                else
                    stage[tid] = fragment<Bits>(p.b, block_column + tid - Plan::rows, p.columns, k, count);
                __syncthreads();
            }
#pragma unroll
            for (unsigned i = 0U; i < tiles; ++i) {
                const unsigned row = wave_row + i * kTile + lane_column;
                const unsigned column = wave_column + i * kTile + lane_column;
                if constexpr (Plan::staged) {
                    a[i] = stage[row];
                    b[i] = stage[Plan::rows + column];
                } else {
                    a[i] = fragment<Bits>(p.a, block_row + row, p.rows, k, count);
                    b[i] = fragment<Bits>(p.b, block_column + column, p.columns, k, count);
                }
            }
#pragma unroll
            for (unsigned m = 0U; m < tiles; ++m)
#pragma unroll
                for (unsigned n = 0U; n < tiles; ++n)
                    sums[m][n] = core::integer_wmma<Bits>(a[m], b[n], sums[m][n]);
            if constexpr (Plan::staged) __syncthreads();
            k += count;
        }

#pragma unroll
        for (unsigned m = 0U; m < tiles; ++m) {
#pragma unroll
            for (unsigned n = 0U; n < tiles; ++n) {
                if constexpr (Raw) {
                    total[m][n] = sums[m][n];
                } else {
                    const unsigned column = block_column + wave_column + n * kTile + lane_column;
                    if (column >= p.columns) continue;
                    const float sb = p.b.scale(column, first);
#pragma unroll
                    for (unsigned e = 0U; e < 8U; ++e) {
                        const unsigned row = block_row + wave_row + m * kTile + lane_row + 2U * e;
                        if (row < p.rows)
                            total[m][n][e] = p.fold(total[m][n][e], sums[m][n][e], p.a.scale(row, first), sb);
                    }
                }
            }
        }
        first = end;
    }

#pragma unroll
    for (unsigned m = 0U; m < tiles; ++m)
#pragma unroll
        for (unsigned n = 0U; n < tiles; ++n) {
            const unsigned column = block_column + wave_column + n * kTile + lane_column;
            if (column >= p.columns) continue;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const unsigned row = block_row + wave_row + m * kTile + lane_row + 2U * e;
                if (row < p.rows) p.store(row, column, total[m][n][e]);
            }
        }
}

template <int Bits, class Plan, bool Raw, class Args>
inline hipError_t launch(const Args& p, hipStream_t stream) {
    const unsigned x = 1U + (p.columns - 1U) / Plan::columns;
    const unsigned y = 1U + (p.rows - 1U) / Plan::rows;
    if (y > 65535U) return hipErrorInvalidValue;
    hipLaunchKernelGGL((gemm<Bits, Plan, Raw, Args>), dim3(x, y), dim3(Plan::threads), 0U, stream, p);
    return hipGetLastError();
}

}  // namespace strix::lowprec::hip_backend::rdna_wmma
