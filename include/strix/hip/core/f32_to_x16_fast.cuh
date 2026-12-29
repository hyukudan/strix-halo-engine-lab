#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_X16_HD __host__ __device__
#else
#define STRIX_X16_HD
#endif

namespace strix::core::f16_dense_tall {

// RNE-only schedule. A block covers 16 rows of one K64 group.
// Adjacent lanes read four consecutive floats each and write two packed pairs.
struct TileRne4 {
    struct Offsets {
        std::size_t src, dst;
    };

    STRIX_X16_HD static constexpr Offsets offsets(unsigned row, unsigned group, unsigned lane,
                                                  unsigned rows, unsigned width) {
        return {std::size_t(row) * width + group * 64U + lane * 4U,
                (std::size_t(group) * rows + row) * 64U + lane * 4U};
    }

    template<class Pair, class Quad, class Convert>
    STRIX_X16_HD static inline void pack(Pair* pairs, Quad v, Convert convert) {
        pairs[0] = Pair{convert(v.x), convert(v.y)};
        pairs[1] = Pair{convert(v.z), convert(v.w)};
    }

    // K64 tiles are complete. Check the row tail before reading the gather map.
    template<class Pair, class Quad, class Half, class Convert>
    STRIX_X16_HD static inline void copy_lane(const float* x, Half* xt, unsigned rows, unsigned width,
                                              unsigned row, unsigned group, unsigned lane,
                                              const unsigned* gather, Convert convert) {
        static_assert(sizeof(Quad) == 4 * sizeof(float) && sizeof(Pair) == 2 * sizeof(Half));
        if (row >= rows) return;
        const auto pos = offsets(row, group, lane, rows, width);
        const float* src = x + (gather ? std::size_t(gather[row]) * width + group * 64U + lane * 4U
                                      : pos.src);
        Half* dst = xt + pos.dst;
        Quad v;
        Pair pairs[2];
#if defined(__HIP_DEVICE_COMPILE__)
        if (!(reinterpret_cast<std::uintptr_t>(src) & 15U))
            __builtin_memcpy(&v, __builtin_assume_aligned(src, 16), sizeof(v));
        else
            __builtin_memcpy(&v, src, sizeof(v));
        pack(pairs, v, convert);
        if (!(reinterpret_cast<std::uintptr_t>(dst) & 7U))
            __builtin_memcpy(__builtin_assume_aligned(dst, 8), pairs, sizeof(pairs));
        else
            __builtin_memcpy(dst, pairs, sizeof(pairs));
#else
        std::memcpy(&v, src, sizeof(v));
        pack(pairs, v, convert);
        std::memcpy(dst, pairs, sizeof(pairs));
#endif
    }

#if defined(__HIPCC__)
    struct Rne {
        __host__ __device__ _Float16 operator()(float x) const { return static_cast<_Float16>(x); }
    };

    __device__ static __forceinline__ void apply_tile(const float* x, _Float16* xt, unsigned rows,
                                                      unsigned width, const unsigned* gather = nullptr) {
        using Pair = _Float16 __attribute__((ext_vector_type(2)));
        copy_lane<Pair, float4>(x, xt, rows, width, blockIdx.x * 16U + threadIdx.x / 16U,
                                blockIdx.y, threadIdx.x % 16U, gather, Rne{});
    }
#endif
};

} // namespace strix::core::f16_dense_tall

#undef STRIX_X16_HD
