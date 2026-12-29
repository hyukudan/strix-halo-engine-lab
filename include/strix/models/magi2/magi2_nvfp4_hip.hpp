#pragma once

#include "magi2_geometry.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_intrinsics.hpp"
#define MAGI2_NV_HD __host__ __device__
#else
#define MAGI2_NV_HD
#endif
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::magi2::nvfp4_hip {
namespace fp = weight::scalar_float;

struct Traits {
    static constexpr unsigned group = 16, packed = group / 2;
    static constexpr unsigned tile = 16, wave = 32, threads = 4 * wave;

    // cuBLAS scale tiles contain 128 rows and four consecutive K groups.
    static MAGI2_NV_HD constexpr Bytes scale_index(unsigned n, unsigned g, unsigned k) {
        return Bytes{n / 128} * 128 * (k / group) + Bytes{g / 4} * 512
             + (n % 32) * 16 + (n / 32 % 4) * 4 + g % 4;
    }

    static MAGI2_NV_HD void expand(const std::uint8_t* src, std::uint8_t block,
                                   float secondary, float* dst) {
        const float s = fp::e4m3(block);
        std::uint8_t pairs[packed];
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(pairs, src, packed);
#pragma unroll
#else
        std::memcpy(pairs, src, packed);
#endif
        for (unsigned i = 0; i < packed; ++i) {
            dst[2*i] = (fp::e2m1(pairs[i] >> 4) * s) * secondary;
            dst[2*i+1] = (fp::e2m1(pairs[i] & 15) * s) * secondary;
        }
    }
};

// One projection of a landed slot. Secondary scales are gathered separately.
template<bool Gate>
struct Plane : Traits {
    static constexpr unsigned rows = Gate ? 4096 : 512, inner = Gate ? 512 : 2048;
    static constexpr unsigned span = Gate ? 0 : 2;
    static_assert(rows * inner / 2 == span_bytes[span] &&
                  rows * inner / group == span_bytes[span+1]);
    const std::uint8_t *codes, *scales;
    float secondary;

    static Plane bind(const std::uint8_t* slot, const float* secondary_pair) {
        return {{}, slot + slot_offsets[span], slot + slot_offsets[span+1], secondary_pair[span/2]};
    }

    MAGI2_NV_HD void unpack(unsigned n, unsigned g, float* dst) const {
        const auto block = scales[scale_index(n, g, inner)];
#if !defined(__HIP_DEVICE_COMPILE__)
        if (block > 0x7e || !(secondary > 0) || !std::isfinite(secondary))
            throw std::invalid_argument("invalid NVFP4 scale");
#endif
        expand(codes + n * (inner / 2) + g * packed, block, secondary, dst);
    }

    // Row-major FP32 WMMA operand at tile coordinates (nt, kt).
    void unpack_tile(unsigned nt, unsigned kt, float* dst) const {
        if (nt >= rows / tile || kt >= inner / group)
            throw std::out_of_range("NVFP4 tile");
        for (unsigned i = 0; i < tile; ++i)
            unpack(nt * tile + i, kt, dst + i * group);
    }
};
#undef MAGI2_NV_HD

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
// gfx1151 wave32. Launch (N/32, ceil(M/32)) blocks of 128 threads.
// X[M,K] contains raw BF16 or FP16 bits, Y[M,N] = X W^T. Caller validates
// scales and selected operand range before launch. No expanded global W.
template<bool Gate, bool BF16 = true>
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
                if constexpr (BF16) f[i] = __builtin_bit_cast(short, fp::bf16_encode(values[i]));
                else f[i] = static_cast<_Float16>(values[i]);
            }
            b[tid] = f;
        } else if (tid < 64) {
            const unsigned row = r + tid - 32;
            Fragment f{};
            if (row < m) __builtin_memcpy(&f, x + Bytes{row} * K + g * 16, sizeof(f));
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
        if (row < m) y[Bytes{row} * N + col] = sum[i];
    }
}
#endif
} // namespace strix::magi2::nvfp4_hip
