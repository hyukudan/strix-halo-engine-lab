#pragma once

#include "../common.cuh"
#include "core/streaming_weight_load.hpp"
#include "strix/cuda_core/dense.hpp"

namespace strix::cuda_core::row_dot {

// acc <- acc + w * x in the documented order. With CC_DENSE_FMA (or UseFma=true) the product is not rounded separately
// (one fused rounding). Default UseFma=false preserves the exact Order::dense8 identity when CC_DENSE_FMA is undefined.
template <bool UseFma = false>
__device__ __forceinline__ float mac(float acc, float w, float x) {
#ifdef CC_DENSE_FMA
    return __fmaf_rn(w, x, acc);
#else
    if constexpr (UseFma) {
        return __fmaf_rn(w, x, acc);
    } else {
        return __fadd_rn(acc, __fmul_rn(w, x));
    }
#endif
}

// ORO consecutive output rows per warp: the x values of a chunk are loaded once and applied to every weight row (identical
// per-(output, row) arithmetic and order as ORO = 1).
template <int R, int ORO, bool UseFma = false>
__device__ __forceinline__ void dot_bf16(const std::uint16_t* wrow, std::size_t row_stride, const float* x, std::uint32_t in,
                                         std::uint32_t rows, int lane, float (&acc)[ORO][R], bool stream_weights = false) {
    const std::uint32_t nch = in >> 3;
#pragma unroll 2
    for (std::uint32_t c = static_cast<std::uint32_t>(lane); c < nch; c += 32) {
        float w[ORO][8];
#pragma unroll
        for (int oi = 0; oi < ORO; ++oi) {
            const auto* packed = reinterpret_cast<const uint4*>(wrow + static_cast<std::size_t>(oi) * row_stride) + c;
            const uint4 u = stream_weights ? core::streaming_weight_load(packed, true) : __ldg(packed);
            w[oi][0] = bf16_lo(u.x); w[oi][1] = bf16_hi(u.x); w[oi][2] = bf16_lo(u.y); w[oi][3] = bf16_hi(u.y);
            w[oi][4] = bf16_lo(u.z); w[oi][5] = bf16_hi(u.z); w[oi][6] = bf16_lo(u.w); w[oi][7] = bf16_hi(u.w);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in + c * 8);
                const float4 a = __ldg(xp), b2 = __ldg(xp + 1);
                const float xv[8] = {a.x, a.y, a.z, a.w, b2.x, b2.y, b2.z, b2.w};
#pragma unroll
                for (int oi = 0; oi < ORO; ++oi) {
                    float sacc = acc[oi][r];
#pragma unroll
                    for (int j = 0; j < 8; ++j) sacc = mac<UseFma>(sacc, w[oi][j], xv[j]);
                    acc[oi][r] = sacc;
                }
            }
        }
    }
}

// The block scale follows the 32 ordered code products. Both the dense
// projection and its mapped shortlist must keep this boundary.
template <int R>
__device__ __forceinline__ void dot_q8(const unsigned char* wrow, const float* x, std::uint32_t in, std::uint32_t rows,
                                       int lane, float (&acc)[R]) {
    const std::uint32_t nb = in >> 5;
    for (std::uint32_t b = static_cast<std::uint32_t>(lane); b < nb; b += 32) {
        const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(wrow + static_cast<std::size_t>(b) * 34);
        const float d = __half2float(__ushort_as_half(__ldg(p)));
        float q[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const std::uint32_t v = __ldg(p + 1 + j);
            q[2 * j] = static_cast<float>(static_cast<std::int8_t>(v & 0xFF));
            q[2 * j + 1] = static_cast<float>(static_cast<std::int8_t>(v >> 8));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in + b * 32);
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 a = xp[k];
                    s = __fadd_rn(s, __fmul_rn(q[4 * k], a.x));
                    s = __fadd_rn(s, __fmul_rn(q[4 * k + 1], a.y));
                    s = __fadd_rn(s, __fmul_rn(q[4 * k + 2], a.z));
                    s = __fadd_rn(s, __fmul_rn(q[4 * k + 3], a.w));
                }
                acc[r] = __fadd_rn(acc[r], __fmul_rn(d, s));
            }
        }
    }
}

// L2 prefetch of the first 4 KiB of this warp's weight row while the predecessor kernel is still running (weights do not depend on it).
template <WeightFormat F>
__device__ __forceinline__ void prefetch_row(const void* w, std::uint32_t o, std::uint32_t in, int lane) {
    const std::size_t row_bytes = F == WeightFormat::bf16 ? static_cast<std::size_t>(in) * 2
                                  : F == WeightFormat::f32 ? static_cast<std::size_t>(in) * 4
                                                           : static_cast<std::size_t>(in >> 5) * 34;
    const char* p = static_cast<const char*>(w) + static_cast<std::size_t>(o) * row_bytes + static_cast<std::size_t>(lane) * 128;
    if (static_cast<std::size_t>(lane) * 128 < row_bytes) asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}


}  // namespace strix::cuda_core::row_dot
