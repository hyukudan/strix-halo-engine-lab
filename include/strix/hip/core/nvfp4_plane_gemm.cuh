#pragma once

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::hip::core::nvfp4_plane {
// gfx1151 wave32. Launch (N/32, ceil(M/32)) blocks of 128 threads.
// X[M,K] contains raw BF16 or FP16 bits, Y[M,N] = X W^T. Caller validates
// scales and selected operand range before launch. No expanded global W.
template<bool Gate, bool BF16 = true, template<bool> class Plane>
__global__ void gemm(const std::uint16_t* x, Plane<Gate> w, float* y, unsigned m) {
    using Element = std::conditional_t<BF16, short, _Float16>;
    using Fragment = Element __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    constexpr unsigned K = Plane<Gate>::inner, N = Plane<Gate>::rows;
    __shared__ Fragment a[32], b[32];
    const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const unsigned r = blockIdx.y * 32, c = blockIdx.x * 32;
    Acc sum{};
    for (unsigned g = 0; g < K / 16; ++g) {
        if (tid < 32) {
            float values[16];
            w.unpack(c + tid, g, values);
            Fragment f;
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                if constexpr (BF16) f[i] = __builtin_bit_cast(short, weight::scalar_float::bf16_encode(values[i]));
                else f[i] = static_cast<_Float16>(values[i]);
            }
            b[tid] = f;
        } else if (tid < 64) {
            const unsigned row = r + tid - 32;
            Fragment f{};
            if (row < m) __builtin_memcpy(&f, x + std::uint64_t{row} * K + g * 16, sizeof(f));
            a[tid - 32] = f;
        }
        __syncthreads();
        // Both half-waves consume identical K16 fragments.
        const Fragment av = a[wave / 2 * 16 + lane % 16];
        const Fragment bv = b[wave % 2 * 16 + lane % 16];
        __syncthreads();
        if constexpr (BF16) sum = STRIX_HIP_WMMA_BF16(av, bv, sum);
        else sum = STRIX_HIP_WMMA_F16(av, bv, sum);
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = r + wave / 2 * 16 + 2 * i + lane / 16;
        const unsigned col = c + wave % 2 * 16 + lane % 16;
        if (row < m) y[std::uint64_t{row} * N + col] = sum[i];
    }
}
} // namespace strix::hip::core::nvfp4_plane
#endif
