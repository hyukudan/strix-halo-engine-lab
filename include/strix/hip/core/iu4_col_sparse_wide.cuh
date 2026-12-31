#pragma once

#include "strix/hip/core/iu4_k4096_col_sparse.cuh"
#include "strix/hip/core/iu4_k4096.cuh"

namespace strix::core::iu4_retile::col_wide {

// Separate buffer, signed bytes [k][n] followed by FP16 scale bits [k/64][n].
// Zero means an inadmissible shape or a byte count that cannot fit size_t.
inline constexpr std::size_t bytes(unsigned n, unsigned k) {
    if (!n || !k || k % 64U || k / 64U > SIZE_MAX / 66U / n) return 0;
    return std::size_t(k / 64U) * 66U * n;
}

#ifdef __HIPCC__
// Caller admits Wave32 and IU4 G64 SoA, supplies disjoint aligned buffers,
// and keeps the prepared weights alive through all downstream stream uses.
inline hipError_t prepare(hipStream_t stream, const std::uint8_t *src, std::uint8_t *dst,
                          unsigned n, unsigned k) {
    if (!bytes(n, k) || !src || !dst || src == dst) return hipErrorInvalidValue;
    const unsigned tiles = (k / 64U + col::waves - 1U) / col::waves;
    const dim3 grid(1U + (n - 1U) / 32U, tiles > 65535U ? 65535U : tiles);
    col::build<0><<<grid, 32 * col::waves, 0, stream>>>(src, dst, n, k);
    return hipGetLastError();
}

// Unclamped BM=1. Zero template width selects runtime K in the shared family.
inline hipError_t launch(hipStream_t stream, const std::uint8_t *data, const float *x,
                         float *y, unsigned n, unsigned k) {
    if (!bytes(n, k) || !data || !x || !y) return hipErrorInvalidValue;
    col::ColGemv<0><<<1U + (n - 1U) / 32U, 32 * col::waves, 0, stream>>>(data, x, y, n, k);
    return hipGetLastError();
}

// MQA output uses the original packed weights and float4-aligned activation.
inline hipError_t launch_mqa_out(hipStream_t stream, const float *x, Projection p, unsigned k) {
    if (k != col::K || !p.rows || p.rows > UINT32_MAX - 7U || !x || !p.weights || !p.output ||
        reinterpret_cast<std::uintptr_t>(x) % 16U || reinterpret_cast<std::uintptr_t>(p.weights) % 16U)
        return hipErrorInvalidValue;
    launch_direct_k4096(stream, x, p, K4096Mode::eight);
    return hipGetLastError();
}
#endif

} // namespace strix::core::iu4_retile::col_wide
