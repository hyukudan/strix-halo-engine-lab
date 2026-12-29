#pragma once

#include <type_traits>

#include "strix/core/lm_head_tile_plan.hpp"
#include "core/act_q8_1.cuh"

namespace strix::core {

namespace lm_head_detail {

__device__ __forceinline__ float dot4(int packed, float4 x) {
    const unsigned p = static_cast<unsigned>(packed);
    return fmaf(float(static_cast<signed char>(p)), x.x,
           fmaf(float(static_cast<signed char>(p >> 8)), x.y,
           fmaf(float(static_cast<signed char>(p >> 16)), x.z,
                float(static_cast<signed char>(p >> 24)) * x.w)));
}

struct Best {
    float value;
    unsigned id;

    __device__ void take(float v, unsigned i) {
        if (v > value || (v == value && i < id)) {
            value = v;
            id = i;
        }
    }
};

} // namespace lm_head_detail

// One tile from plan_lm_head_tiles(M, {8,16}) or fixed caps {BM,BM}.
// Launch <<<ceil(vocab/8),256>>> on wave32. All pointers are batch bases.
// W: [vocab,k/2] signed nibbles (low first), then [vocab,k/64] FP16 scales.
// X: [M,k] FP32 or Q8_1 int8 with float scales [M,k/64] (nullptr for FP32).
// W and X must be 16-byte aligned, k a positive multiple of 64, vocab > 0.
// Partials: [M,gridDim.x]. Clear bad_flag before the first tile.
template<int BM, class T>
__global__ void lm_head_masked_argmax_partial(
    const std::uint8_t *weights, const T *x, const float *scales,
    float *part_val, unsigned *part_id, unsigned *bad_flag,
    unsigned k, unsigned vocab, LmHeadTile tile) {
    static_assert(BM == 8 || BM == 16);
    constexpr bool quant = std::is_same_v<T, std::int8_t>;
    static_assert(quant || std::is_same_v<T, float>);
    if (tile.physical_bm != BM || tile.valid_rows < 1 || tile.valid_rows > BM ||
        tile.row_offset < 0 || tile.row_mask != ((1U << tile.valid_rows) - 1U)) return;

    __shared__ float logits[BM][8];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned first = blockIdx.x * 8, r = first + warp;
    if (r < vocab) {
        const unsigned groups = k / 64;
        const auto *w = reinterpret_cast<const uint4 *>(weights + size_t(r) * (k / 2));
        const auto *d = reinterpret_cast<const std::uint16_t *>(weights + size_t(vocab) * (k / 2))
                        + size_t(r) * groups;
        float sum[BM]{};
        for (unsigned j = lane; j < k / 32; j += 32) {
            const uint4 v = act_q8_1::load_nt_u4(w + j);
            const float dw = act_q8_1::f16_bits_to_f32(d[j / 2]);
            const unsigned words[] = {v.x, v.y, v.z, v.w};
            int a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                act_q8_1::unpack_i4x8_to_i8x4_pair(words[i], a[i], b[i]);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (!(tile.row_mask & (1U << m))) continue;
                const size_t row = size_t(tile.row_offset) + m;
                const T *src = x + row * k + j * 32;
                if constexpr (quant) {
                    const auto *p = reinterpret_cast<const int2 *>(src);
                    int lo = 0, hi = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lo = act_q8_1::dot4_i8(a[i], p[i].x, lo);
                        hi = act_q8_1::dot4_i8(b[i], p[i].y, hi);
                    }
                    sum[m] = fmaf(dw * scales[row * groups + j / 2], float(lo + hi), sum[m]);
                } else {
                    const auto *p = reinterpret_cast<const float4 *>(src);
                    float g = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        g += lm_head_detail::dot4(a[i], p[2*i]) + lm_head_detail::dot4(b[i], p[2*i+1]);
                    sum[m] = fmaf(dw, g, sum[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (!(tile.row_mask & (1U << m))) continue;
            const float value = act_q8_1::warp_sum32(sum[m]);
            if (lane == 0) {
                if (!isfinite(value)) atomicExch(bad_flag, 1U);
                logits[m][warp] = value;
            }
        }
    }
    __syncthreads();
    const unsigned m = threadIdx.x;
    if (m >= unsigned(tile.valid_rows)) return;
    lm_head_detail::Best best{-__int_as_float(0x7f800000), ~0U};
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        if (first + i < vocab) best.take(logits[m][i], first + i);
    const size_t index = (size_t(tile.row_offset) + m) * gridDim.x + blockIdx.x;
    part_val[index] = best.value;
    part_id[index] = best.id;
}

// Launch <<<M,256>>> once after all tiles. Reads only partials, never weights.
static __global__ void lm_head_masked_argmax_final(
    const float *part_val, const unsigned *part_id, unsigned blocks,
    unsigned *ids, float *values) {
    __shared__ lm_head_detail::Best winners[8];
    const unsigned m = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t base = size_t(m) * blocks;
    lm_head_detail::Best best{-__int_as_float(0x7f800000), ~0U};
    for (unsigned i = threadIdx.x; i < blocks; i += 256)
        best.take(part_val[base + i], part_id[base + i]);
    for (int delta = 16; delta; delta /= 2) {
#if defined(__HIPCC__)
        best.take(__shfl_down(best.value, delta, 32), __shfl_down(best.id, delta, 32));
#else
        best.take(__shfl_down_sync(~0U, best.value, delta), __shfl_down_sync(~0U, best.id, delta));
#endif
    }
    if (lane == 0) winners[warp] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned i = 1; i < 8; ++i) best.take(winners[i].value, winners[i].id);
        ids[m] = best.id;
        values[m] = best.value;
    }
}

} // namespace strix::core
