#pragma once
// Shared HIP body of the folded value head mix (host contract: attn_core/value_head_mix_reference.hpp
// apply_folded_value_head_mix_reference; the per-element form is core/row_transforms.hpp FoldedHeadMix):
//   out[row][h][d] = fma chain over g = 0 .. Heads - 1 ascending from +0 of folded[h][g] * in[row][g][d].
// Tile form: one work-group = one row x 64 columns. The Heads x 64 inputs are staged into LDS once (the per-element form
// re-reads each input once per output head, Heads times, from L2); thread (part, d) then runs the chains of the Heads / 4
// heads part * Heads / 4 .. of column d, each the per-element chain in the same order with the same fused multiply-adds,
// so every output has the per-element form's bits. folded[h][g] is wave-uniform (scalar loads). in and out are disjoint.
// Layouts: in / out [rows][Heads][width] FP32, width % 64 == 0; folded [Heads][Heads] FP32.
// Rounded I/O (Rounding, default none): input = the stage reads bf16_round(in) (the bits of a BF16-round pass over `in`
// before the mix); columns = per head, output columns d < columns are stored bf16_round(acc) (the bits of a BF16-round
// pass over those columns after the mix; the others keep FP32 for a later step that rounds them itself, e.g. a rope
// that rounds the columns it rotates). columns % 64 == 0, so the store's choice is uniform per work-group.
// Home: shared (attn_core); no model names. Bound by: ERNIE 5.5 VHA (64 heads, widths 512 and 256).
#include <hip/hip_runtime.h>

#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>

namespace strix::attn_core::value_head_mix {

inline constexpr unsigned kColumns = 64U, kParts = 4U, kThreads = kColumns * kParts;

struct Rounding {
    bool input = false;     // stage bf16_round(in)
    unsigned columns = 0;   // per head, store bf16_round(out) for columns [0, columns)
};

template <unsigned Heads, bool RoundIn>
__global__ void __launch_bounds__(kThreads) folded_tile_kernel(const float* in, const float* folded, float* out, unsigned width,
                                                               unsigned round_columns) {
#pragma clang fp contract(off)  // the chain's only fused operation is its explicit fmaf
    static_assert(Heads % kParts == 0U && Heads <= 128U);
    constexpr unsigned kPer = Heads / kParts;
    __shared__ float tile[Heads][kColumns];
    const unsigned d = threadIdx.x % kColumns;
    const auto part =  // 64 threads = 2 whole waves per part
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / kColumns)));
    const std::size_t base = std::size_t{blockIdx.y} * Heads * width + std::size_t{blockIdx.x} * kColumns + d;
    for (unsigned g = part; g < Heads; g += kParts) {
        const float v = in[base + std::size_t{g} * width];
        tile[g][d] = RoundIn ? ::strix::weight::scalar_float::bf16_round(v) : v;
    }
    __syncthreads();
    const float* f = folded + std::size_t{part} * kPer * Heads;
    float acc[kPer];
#pragma unroll
    for (unsigned k = 0; k < kPer; ++k) acc[k] = 0.0F;
    for (unsigned g = 0; g < Heads; ++g) {
        const float v = tile[g][d];
#pragma unroll
        for (unsigned k = 0; k < kPer; ++k) acc[k] = __builtin_fmaf(f[k * Heads + g], v, acc[k]);
    }
    const bool round = blockIdx.x * kColumns < round_columns;  // uniform per work-group (round_columns % 64 == 0)
#pragma unroll
    for (unsigned k = 0; k < kPer; ++k)
        out[base + std::size_t{part * kPer + k} * width] = round ? ::strix::weight::scalar_float::bf16_round(acc[k]) : acc[k];
}

// rows x Heads x width FP32 (width % 64 == 0, rows <= 65535 per launch; rounding.columns <= width, % 64 == 0).
template <unsigned Heads>
inline hipError_t folded(const float* in, const float* folded_matrix, float* out, unsigned rows, unsigned width,
                         hipStream_t stream, Rounding rounding = {}) {
    if (rows == 0U || width == 0U || width % kColumns != 0U || rows > 65535U || rounding.columns > width ||
        rounding.columns % kColumns != 0U)
        return hipErrorInvalidValue;
    const dim3 grid(width / kColumns, rows);
    if (rounding.input)
        folded_tile_kernel<Heads, true><<<grid, kThreads, 0, stream>>>(in, folded_matrix, out, width, rounding.columns);
    else
        folded_tile_kernel<Heads, false><<<grid, kThreads, 0, stream>>>(in, folded_matrix, out, width, rounding.columns);
    return hipGetLastError();
}

}  // namespace strix::attn_core::value_head_mix
