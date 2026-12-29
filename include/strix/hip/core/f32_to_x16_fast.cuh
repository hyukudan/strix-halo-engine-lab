#pragma once

#include <cstddef>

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

#if defined(__HIPCC__)
    struct Rne {
        __host__ __device__ _Float16 operator()(float x) const { return static_cast<_Float16>(x); }
    };

    __device__ static __forceinline__ void apply_tile(const float* x, _Float16* xt, unsigned rows,
                                                      unsigned width) {
        const unsigned row = blockIdx.x * 16U + threadIdx.x / 16U;
        if (row >= rows) return;
        const auto pos = offsets(row, blockIdx.y, threadIdx.x % 16U, rows, width);
        const float4 v = *reinterpret_cast<const float4*>(x + pos.src);
        using Pair = _Float16 __attribute__((ext_vector_type(2)));
        Pair pairs[2];
        pack(pairs, v, Rne{});
        __builtin_memcpy(xt + pos.dst, pairs, sizeof(pairs));
    }
#endif
};

} // namespace strix::core::f16_dense_tall

#undef STRIX_X16_HD
