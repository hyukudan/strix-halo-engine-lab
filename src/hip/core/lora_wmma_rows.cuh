#pragma once
// Shared HIP BF16/FP32-acc WMMA 64x64 row-major GEMM kernels for LoRA bypass (down & fused up+add).
// Mirrors the wave32 64x64 tile geometry and BF16 RNE rounding of src/core/bf16_wmma_rows.hip.
// Supports arbitrary row pitches (x_ld, y_ld) and fuses y = bf16(fmaf(s, bf16(t B^T), y)).

#include "core/lds_barrier.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::hip::core::lora_wmma {

using Short16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) u |= 0x00400000U;
    else u += 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

// t[m, n] = bf16(sum_k x[m, k] * w[n, k]), ascending K16 FP32 accumulators via WMMA.
// Template parameter gives weak/comdat linkage so headers included by multiple TUs never collide.
template <int = 0>
__global__ __launch_bounds__(128) void down_wmma_kernel(const std::uint16_t* __restrict__ x,
                                                        std::uint64_t x_ld,
                                                        const std::uint16_t* __restrict__ w,
                                                        std::uint32_t m,
                                                        std::uint32_t n,
                                                        std::uint32_t k,
                                                        std::uint16_t* __restrict__ t) {
    __shared__ __align__(16) short a_s[64 * 16];
    __shared__ __align__(16) short b_s[64 * 16];
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    const unsigned r0 = blockIdx.y * 64U, c0 = blockIdx.x * 64U;
    const unsigned wm = (wave / 2U) * 32U, wn = (wave % 2U) * 32U;
    Float8 acc[2][2]{};
    for (unsigned base = 0; base < k; base += 16U) {
        for (unsigned i = tid; i < 64U * 16U; i += 128U) {
            const unsigned row = i / 16U, col = i % 16U;
            a_s[i] = (r0 + row < m) ? static_cast<short>(x[static_cast<std::uint64_t>(r0 + row) * x_ld + base + col]) : 0;
            b_s[i] = (c0 + row < n) ? static_cast<short>(w[static_cast<std::uint64_t>(c0 + row) * k + base + col]) : 0;
        }
        ::strix::core::lds_barrier();
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const Short16 av = *reinterpret_cast<const Short16*>(a_s + (wm + i * 16U + lane % 16U) * 16U);
#pragma unroll
            for (unsigned j = 0; j < 2U; ++j) {
                const Short16 bv = *reinterpret_cast<const Short16*>(b_s + (wn + j * 16U + lane % 16U) * 16U);
                acc[i][j] = STRIX_HIP_WMMA_BF16(av, bv, acc[i][j]);
            }
        }
        ::strix::core::lds_barrier();
    }
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = r0 + wm + i * 16U + 2U * e + lane / 16U;
                const unsigned c = c0 + wn + j * 16U + lane % 16U;
                if (r < m && c < n) {
                    t[static_cast<std::uint64_t>(r) * n + c] = f32_to_bf16_rne(acc[i][j][e]);
                }
            }
        }
    }
}

// y[m, o] = bf16(fmaf(s, bf16(sum_j t[m, j] * b[o, j]), y[m, o])), ascending K16 FP32 accumulators via WMMA.
template <int = 0>
__global__ __launch_bounds__(128) void up_add_wmma_kernel(const std::uint16_t* __restrict__ t,
                                                          std::uint32_t m,
                                                          const std::uint16_t* __restrict__ b,
                                                          std::uint32_t rank,
                                                          std::uint32_t n,
                                                          float s,
                                                          std::uint16_t* __restrict__ y,
                                                          std::uint64_t y_ld) {
    __shared__ __align__(16) short a_s[64 * 16];
    __shared__ __align__(16) short b_s[64 * 16];
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    const unsigned r0 = blockIdx.y * 64U, c0 = blockIdx.x * 64U;
    const unsigned wm = (wave / 2U) * 32U, wn = (wave % 2U) * 32U;
    Float8 acc[2][2]{};
    for (unsigned base = 0; base < rank; base += 16U) {
        for (unsigned i = tid; i < 64U * 16U; i += 128U) {
            const unsigned row = i / 16U, col = i % 16U;
            a_s[i] = (r0 + row < m) ? static_cast<short>(t[static_cast<std::uint64_t>(r0 + row) * rank + base + col]) : 0;
            b_s[i] = (c0 + row < n) ? static_cast<short>(b[static_cast<std::uint64_t>(c0 + row) * rank + base + col]) : 0;
        }
        ::strix::core::lds_barrier();
#pragma unroll
        for (unsigned i = 0; i < 2U; ++i) {
            const Short16 av = *reinterpret_cast<const Short16*>(a_s + (wm + i * 16U + lane % 16U) * 16U);
#pragma unroll
            for (unsigned j = 0; j < 2U; ++j) {
                const Short16 bv = *reinterpret_cast<const Short16*>(b_s + (wn + j * 16U + lane % 16U) * 16U);
                acc[i][j] = STRIX_HIP_WMMA_BF16(av, bv, acc[i][j]);
            }
        }
        ::strix::core::lds_barrier();
    }
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = r0 + wm + i * 16U + 2U * e + lane / 16U;
                const unsigned c = c0 + wn + j * 16U + lane % 16U;
                if (r < m && c < n) {
                    const float l = bf16_to_f32(f32_to_bf16_rne(acc[i][j][e]));
                    std::uint16_t& yo = y[static_cast<std::uint64_t>(r) * y_ld + c];
                    yo = f32_to_bf16_rne(__builtin_fmaf(s, l, bf16_to_f32(yo)));
                }
            }
        }
    }
}

inline void launch_down(const std::uint16_t* x, std::uint64_t x_ld, std::uint32_t rows, std::uint32_t k,
                        const std::uint16_t* a, std::uint16_t* t, hipStream_t stream, std::uint32_t rank) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, down_wmma_kernel<0>,
                         dim3((rank + 63U) / 64U, (rows + 63U) / 64U), dim3(128), 0, stream,
                         x, x_ld, a, rows, rank, k, t);
}

inline void launch_up_add(const std::uint16_t* t, std::uint32_t rows, const std::uint16_t* b, std::uint32_t n,
                          float s, std::uint16_t* y, std::uint64_t y_ld, hipStream_t stream, std::uint32_t rank) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, up_add_wmma_kernel<0>,
                         dim3((n + 63U) / 64U, (rows + 63U) / 64U), dim3(128), 0, stream,
                         t, rows, b, rank, n, s, y, y_ld);
}

}  // namespace strix::hip::core::lora_wmma
