#pragma once
// Shared HIP body of the folded value head mix (host contract: attn_core/value_head_mix_reference.hpp
// apply_folded_value_head_mix_reference; the per-element form is core/row_transforms.hpp FoldedHeadMix):
//   out[row][h][d] = fma chain over g = 0 .. Heads - 1 ascending from +0 of folded[h][g] * in[row][g][d].
// Tile form: one work-group = one row x 64 columns. The Heads x 64 inputs are staged into LDS once (the per-element form
// re-reads each input once per output head, Heads times, from L2); thread (part, d) then runs the chains of the Heads / 4
// heads part * Heads / 4 .. of column d, each the per-element chain in the same order with the same fused multiply-adds,
// so every output has the per-element form's bits. folded[h][g] is wave-uniform (scalar loads). in and out are disjoint.
// Layouts: in / out [rows][Heads][width] FP32, width % 64 == 0; folded [Heads][Heads] FP32.
// Home: shared (attn_core); no model names. Bound by: ERNIE 5.5 VHA (64 heads, widths 512 and 256).
#include <hip/hip_runtime.h>

#include <cstddef>

namespace strix::attn_core::value_head_mix {

inline constexpr unsigned kColumns = 64U, kParts = 4U, kThreads = kColumns * kParts;

template <unsigned Heads>
__global__ void __launch_bounds__(kThreads) folded_tile_kernel(const float* in, const float* folded, float* out, unsigned width) {
#pragma clang fp contract(off)  // the chain's only fused operation is its explicit fmaf
    static_assert(Heads % kParts == 0U && Heads <= 128U);
    constexpr unsigned kPer = Heads / kParts;
    __shared__ float tile[Heads][kColumns];
    const unsigned d = threadIdx.x % kColumns;
    const auto part =  // 64 threads = 2 whole waves per part
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / kColumns)));
    const std::size_t base = std::size_t{blockIdx.y} * Heads * width + std::size_t{blockIdx.x} * kColumns + d;
    for (unsigned g = part; g < Heads; g += kParts) tile[g][d] = in[base + std::size_t{g} * width];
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
#pragma unroll
    for (unsigned k = 0; k < kPer; ++k) out[base + std::size_t{part * kPer + k} * width] = acc[k];
}

// rows x Heads x width FP32 (width % 64 == 0, rows <= 65535 per launch).
template <unsigned Heads>
inline hipError_t folded(const float* in, const float* folded_matrix, float* out, unsigned rows, unsigned width,
                         hipStream_t stream) {
    if (rows == 0U || width == 0U || width % kColumns != 0U || rows > 65535U) return hipErrorInvalidValue;
    folded_tile_kernel<Heads><<<dim3(width / kColumns, rows), kThreads, 0, stream>>>(in, folded_matrix, out, width);
    return hipGetLastError();
}

}  // namespace strix::attn_core::value_head_mix
