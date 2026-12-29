#pragma once

#include <cmath>
#include <cstddef>
#include "strix/numeric/f16_bits.hpp"

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define STRIX_COL_HD __host__ __device__
#else
#define STRIX_COL_HD
#endif

namespace strix::core::iu4_retile::col {

inline constexpr unsigned K = 4096, groups = K / 64, waves = 8;
inline constexpr std::size_t bytes(unsigned n) {
    return std::size_t(n) * (K + groups * sizeof(std::uint16_t));
}

// Expand signed IU4 without requantization. Planes are [K][N] and [K/64][N].
STRIX_COL_HD inline void build_group(const std::uint8_t *src, std::uint8_t *dst,
                                     unsigned n, unsigned row, unsigned g) {
    const auto plane = std::size_t(n) * K;
    const auto i = std::size_t(row) * groups + g;
    reinterpret_cast<std::uint16_t *>(dst + plane)[g * n + row] =
        reinterpret_cast<const std::uint16_t *>(src + plane / 2)[i];
    auto *q = reinterpret_cast<std::int8_t *>(dst);
    for (unsigned j = 0; j < 32; ++j) {
        const unsigned b = src[i * 32 + j];
        const auto offset = std::size_t(g * 64 + j * 2) * n + row;
        q[offset] = static_cast<std::int8_t>(int((b & 15U) ^ 8U) - 8);
        q[offset + n] = static_cast<std::int8_t>(int((b >> 4) ^ 8U) - 8);
    }
}

// One wave walks the same activations for 32 adjacent outputs. The branch
// precedes the code load across every wave covering this activation.
STRIX_COL_HD inline float partial(const std::uint8_t *data, const float *x,
                                  unsigned n, unsigned row, unsigned wave) {
    const auto *q = reinterpret_cast<const std::int8_t *>(data);
    const auto *d = reinterpret_cast<const std::uint16_t *>(data + std::size_t(n) * K);
    float sum = 0.f;
    for (unsigned g = wave; g < groups; g += waves) {
        float dot = 0.f;
        for (unsigned j = 0; j < 64; ++j) {
            const unsigned k = g * 64 + j;
            const float a = x[k];
            if (a != 0.f) dot = fmaf(a, float(q[std::size_t(k) * n + row]), dot);
        }
        sum = fmaf(numeric::f16_bits::f16_bits_to_f32(d[g * n + row]), dot, sum);
    }
    return sum;
}

#ifdef __HIPCC__
static __global__ void build(const std::uint8_t *src, std::uint8_t *dst, unsigned n) {
    const unsigned row = blockIdx.x * 32U + threadIdx.x % 32U;
    if (row < n) build_group(src, dst, n, row, blockIdx.y * waves + threadIdx.x / 32U);
}

static __global__ void ColGemv(const std::uint8_t *data, const float *x, float *y, unsigned n) {
    __shared__ float sums[waves][32];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const unsigned row = blockIdx.x * 32U + lane;
    sums[wave][lane] = row < n ? partial(data, x, n, row, wave) : 0.f;
    __syncthreads();
    if (wave == 0 && row < n) {
        float sum = 0.f;
        for (unsigned i = 0; i < waves; ++i) sum += sums[i][lane];
        y[row] = sum;
    }
}

inline void prepare(hipStream_t stream, const std::uint8_t *src, std::uint8_t *dst, unsigned n) {
    build<<<dim3((n + 31U) / 32U, groups / waves), 32 * waves, 0, stream>>>(src, dst, n);
}

inline void launch(hipStream_t stream, const std::uint8_t *data, const float *x, float *y, unsigned n) {
    ColGemv<<<(n + 31U) / 32U, 32 * waves, 0, stream>>>(data, x, y, n);
}
#endif

} // namespace strix::core::iu4_retile::col
#undef STRIX_COL_HD
