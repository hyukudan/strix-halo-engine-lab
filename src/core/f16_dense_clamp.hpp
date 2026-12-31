#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strix::core::f16_dense_tall {

#if defined(__HIPCC__)
#define STRIX_CLAMP_INLINE __device__ __forceinline__
struct ClampExchange {
    __device__ __forceinline__ float operator()(float v, unsigned mask) const {
        return __shfl_xor(v, static_cast<int>(mask), 8);
    }
};
#else
#define STRIX_CLAMP_INLINE inline
#endif

STRIX_CLAMP_INLINE float clamp_relu2(float v, float clamp) {
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

// IU4A4's LDS transpose already supplies adjacent FP32 columns. Keep the
// scalar arithmetic and pack only the final write, including on short rows.
template <class Pack>
STRIX_CLAMP_INLINE void store_clamp_chunk(float* row, unsigned column, unsigned count,
                                         float clamp, Pack values) {
    static_assert(sizeof(Pack) == 4 * sizeof(float));
    if (column >= count) return;
    float* dst = row + column;
    if (count - column >= 4U && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) values[i] = clamp_relu2(values[i], clamp);
        __builtin_memcpy(__builtin_assume_aligned(dst, 16), &values, sizeof(values));
    } else {
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i)
            if (i < count - column) dst[i] = clamp_relu2(values[i], clamp);
    }
}

namespace clamp_detail {
// Swap register indices i and i^bit in lanes with that bit set. Constant
// subscripts keep the fragment in registers through the two permutations.
template <unsigned Bit, class T>
STRIX_CLAMP_INLINE void permute(T (&a)[8], unsigned lane) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        if ((i & Bit) == 0 && (lane & Bit)) {
            const T tmp = a[i];
            a[i] = a[i ^ Bit];
            a[i ^ Bit] = tmp;
        }
    }
}

template <class T>
STRIX_CLAMP_INLINE void rotate_xor(T (&a)[8], unsigned lane) {
    permute<1>(a, lane);
    permute<2>(a, lane);
    permute<4>(a, lane);
}
}  // namespace clamp_detail

// Eight adjacent lanes own eight columns, each with eight same-parity rows.
// After the first permutation slot i in lane l holds row l^i. Exchanging
// with lane l^i gives row l, column l^i. Undo the permutation for row order.
template <class T, class Pack, class Fragment, class Exchange>
STRIX_CLAMP_INLINE void store_clamp_fragment(T* out, unsigned stride, unsigned rows, unsigned alive,
                                            unsigned limit, unsigned column, unsigned row0, unsigned lane,
                                            float clamp, const Fragment& acc, Exchange exchange) {
    static_assert(sizeof(Pack) == 16);
    constexpr unsigned width = 16 / sizeof(T);
    float a[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        a[j] = column < alive ? clamp_relu2(acc[j], clamp) : 0.0f;
    clamp_detail::rotate_xor(a, lane);
#pragma unroll
    for (unsigned j = 1; j < 8; ++j) a[j] = exchange(a[j], j);
    clamp_detail::rotate_xor(a, lane);

    const unsigned r = row0 + 2U * (lane & 7U) + (lane >> 4U);
    const unsigned c = column & ~7U;
    if (r >= rows || c >= limit) return;
    const std::size_t offset = sizeof(T) == 2 ? (std::size_t(c >> 6U) * rows + r) * 64U + (c & 63U)
                                              : std::size_t(r) * stride + c;
    T* dst = out + offset;
    if (limit - c >= 8U && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
#pragma unroll
        for (unsigned i = 0; i < 8; i += width) {
            T values[width];
#pragma unroll
            for (unsigned k = 0; k < width; ++k) values[k] = static_cast<T>(a[i + k]);
            Pack piece;
            __builtin_memcpy(&piece, values, sizeof(piece));
            __builtin_memcpy(__builtin_assume_aligned(dst + i, 16), &piece, sizeof(piece));
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            if (i < limit - c) dst[i] = static_cast<T>(a[i]);
    }
}
#undef STRIX_CLAMP_INLINE
}  // namespace strix::core::f16_dense_tall
