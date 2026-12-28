#pragma once

#include <strix/moe/w2_lossless_col.hpp>
#include <cuda_runtime.h>
#include <cuda_fp4.h>

namespace strix::moe {
namespace w2_col_detail {

inline constexpr unsigned threads = 128;
static_assert(kMxfp4BlockElements == 32);

__device__ __forceinline__ float scale_float(unsigned s) {
    // E8M0 byte zero is 2^-127, a subnormal in FP32.
    return __uint_as_float(s == 0 ? 0x00400000U : s == 255 ? 0x7fc00000U : s << 23);
}

template<unsigned Rows>
__global__ __launch_bounds__(threads) void gather(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, const int* ids,
    std::size_t experts, std::size_t mid, std::size_t out) {
    const std::size_t slot = blockIdx.y;
    const int id = ids ? ids[slot] : static_cast<int>(slot);
    const std::size_t e = static_cast<std::size_t>(id);
    const std::size_t r = (std::size_t(blockIdx.x) * threads + threadIdx.x) * Rows;
    const unsigned lane = threadIdx.x & 31U;
    if (r - lane * Rows >= out) return; // Only whole warps may exit before shuffles.

    float sum[Rows] = {};
    if (id >= 0 && e < experts) {
        const auto stride = out / 2;
        for (std::size_t k = 0; k < mid; k += 32) {
            const float a = x[slot * mid + k + lane];
            unsigned mask = __ballot_sync(0xffffffffU, a != 0.0F);
            if (!mask) continue;
            const auto base = e * mid + k;
            unsigned s = 0;
            if (r < out) {
                const auto* p = scales + (base / 32) * out + r;
                if constexpr (Rows == 4) s = *reinterpret_cast<const unsigned*>(p);
                else s = *reinterpret_cast<const unsigned short*>(p);
            }
            float scale[Rows];
#pragma unroll
            for (unsigned i = 0; i < Rows; ++i)
                scale[i] = scale_float((s >> (8 * i)) & 255U);

            while (mask) {
                const unsigned j = __ffs(mask) - 1;
                mask &= mask - 1;
                const float v = __shfl_sync(0xffffffffU, a, j);
                if (r >= out) continue;
                const auto* p = codes + (base + j) * stride + r / 2;
                unsigned packed;
                if constexpr (Rows == 4) packed = *reinterpret_cast<const unsigned short*>(p);
                else packed = *p;
#pragma unroll
                for (unsigned i = 0; i < Rows; i += 2) {
                    const __half2 h = __nv_cvt_fp4x2_to_halfraw2(
                        static_cast<unsigned char>(packed >> (4 * i)), __NV_E2M1);
                    const float2 f = __half22float2(h);
                    // Match the non-contracted host dot, including product rounding.
                    const float lo = __fmul_rn(f.x, scale[i]);
                    const float hi = __fmul_rn(f.y, scale[i + 1]);
                    sum[i] = __fadd_rn(sum[i], __fmul_rn(lo, v));
                    sum[i + 1] = __fadd_rn(sum[i + 1], __fmul_rn(hi, v));
                }
            }
        }
    }
    if (r < out) {
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i) y[slot * out + r + i] = sum[i];
    }
}
} // namespace w2_col_detail

// Non-overlapping device buffers: contiguous layout planes, x[slots,mid], y[slots,out].
// Null IDs select expert = slot. Invalid explicit IDs produce a zero output row.
// Use finite weights and activations, FTZ off and a non-contracting host reference.
[[nodiscard]] inline cudaError_t launch_sparse_w2_lossless_col_dot(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_x, float* d_y, std::size_t slots,
    const int* d_expert_ids = nullptr, cudaStream_t stream = nullptr) {
    using namespace w2_col_detail;
    if (!d_weights || !d_x || !d_y || !slots || slots > 65535 ||
        (!d_expert_ids && slots > layout.num_experts) ||
        layout.mid_dim > SIZE_MAX / sizeof(float) / slots ||
        layout.out_dim > SIZE_MAX / sizeof(float) / slots ||
        (reinterpret_cast<std::uintptr_t>(d_weights) & 1U)) return cudaErrorInvalidValue;
    const bool wide = layout.out_dim % 4 == 0 &&
                      (reinterpret_cast<std::uintptr_t>(d_weights) & 3U) == 0;
    const auto blocks = (layout.out_dim - 1) / (threads * (wide ? 4 : 2)) + 1;
    if (blocks > 0x7fffffffU) return cudaErrorInvalidConfiguration;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(slots));
    const auto* scales = d_weights + layout.codes_bytes;
    if (wide)
        gather<4><<<grid, threads, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                               layout.num_experts, layout.mid_dim, layout.out_dim);
    else
        gather<2><<<grid, threads, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                               layout.num_experts, layout.mid_dim, layout.out_dim);
    return cudaGetLastError();
}
} // namespace strix::moe
