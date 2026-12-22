#pragma once
// Shared HIP specialized 2-slot attention partial merge kernel (bit-identical to attn::merge_kernel for nslots == 2).
// Intended for the TP2 sequence-parallel path at src/h3/dist/device_dist.hip:1277:
//
//   3-line hook (after sibling Astra's i4 guard changes settle):
//     #include "hip/core/attn_merge_kernels.cuh"
//     // replace: attn::launch_merge(P, 2, attn::Output{ao, nullptr, kInner}, sv);
//     strix::hip::core::attn_merge::launch_merge2_bf16(P.o, P.ml, P.rows, P.heads, P.dim, ao, kInner, s);

#include "strix/hip/legacy_launch.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::hip::core::attn_merge {

using f4 = float __attribute__((ext_vector_type(4)));
using u32x4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float slot_weight(float mc, float M) {
    return mc == -__builtin_inff() ? 0.0F : __builtin_amdgcn_exp2f(mc - M);
}

__device__ __forceinline__ float normalise(float O, float L) {
    return L == 0.0F ? 0.0F : O / L;
}

__device__ __forceinline__ unsigned short bf16_rne(float a) {
    const unsigned u = __builtin_bit_cast(unsigned, a);
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<unsigned short>((u >> 16U) | 0x40U);
    return static_cast<unsigned short>((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}

// One thread per (row, head, 8 dims). Unrolled 2-slot canonical merge in slot order (0, 1).
__global__ __launch_bounds__(256) void merge2_bf16_kernel(const float* __restrict__ o,
                                                            const float* __restrict__ ml,
                                                            std::uint32_t rows,
                                                            std::uint32_t heads,
                                                            std::uint32_t dim,
                                                            std::uint16_t* __restrict__ out,
                                                            std::uint64_t out_rs) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * 256U + threadIdx.x;
    const unsigned groups = dim / 8U;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * heads * groups;
    if (idx >= total) return;
    const unsigned g = static_cast<unsigned>(idx % groups);
    const std::uint64_t rh = idx / groups;
    const unsigned head = static_cast<unsigned>(rh % heads), row = static_cast<unsigned>(rh / heads);
    const std::uint64_t slot_stride = static_cast<std::uint64_t>(heads) * rows;
    const std::uint64_t pr0 = static_cast<std::uint64_t>(head) * rows + row;
    const std::uint64_t pr1 = pr0 + slot_stride;

    const float mc0 = ml[2U * pr0], l0 = ml[2U * pr0 + 1U];
    const float mc1 = ml[2U * pr1], l1 = ml[2U * pr1 + 1U];
    const float M = __builtin_fmaxf(mc0, mc1);
    const float e0 = slot_weight(mc0, M), e1 = slot_weight(mc1, M);
    const float L = l0 * e0 + l1 * e1;

    const float* p0 = o + pr0 * dim + 8U * g;
    const float* p1 = o + pr1 * dim + 8U * g;
    const f4 lo0 = *reinterpret_cast<const f4*>(p0), hi0 = *reinterpret_cast<const f4*>(p0 + 4U);
    const f4 lo1 = *reinterpret_cast<const f4*>(p1), hi1 = *reinterpret_cast<const f4*>(p1 + 4U);
    const float v0[8] = {lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
    const float v1[8] = {lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};

    unsigned w[4];
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const float o_lo = v0[2U * i] * e0 + v1[2U * i] * e1;
        const float o_hi = v0[2U * i + 1U] * e0 + v1[2U * i + 1U] * e1;
        w[i] = static_cast<unsigned>(bf16_rne(normalise(o_lo, L))) |
               (static_cast<unsigned>(bf16_rne(normalise(o_hi, L))) << 16U);
    }
    const std::uint64_t out_idx = static_cast<std::uint64_t>(row) * out_rs + head * dim + 8U * g;
    *reinterpret_cast<__attribute__((address_space(1))) u32x4*>(
        reinterpret_cast<std::uintptr_t>(out + out_idx)) = u32x4{w[0], w[1], w[2], w[3]};
}

inline void launch_merge2_bf16(const float* o, const float* ml, std::uint32_t rows, std::uint32_t heads,
                               std::uint32_t dim, std::uint16_t* out, std::uint64_t out_rs, hipStream_t stream) {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * heads * (dim / 8U);
    if (!total) return;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, merge2_bf16_kernel,
                         dim3(static_cast<unsigned>((total + 255U) / 256U)), dim3(256), 0, stream,
                         o, ml, rows, heads, dim, out, out_rs);
}

}  // namespace strix::hip::core::attn_merge
