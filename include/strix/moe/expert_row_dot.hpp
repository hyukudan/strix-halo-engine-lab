#pragma once

#include <strix/moe/expert_row_pack.hpp>
#include <strix/weight/formats/scalar_float.hpp>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROW_DOT_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROW_DOT_INLINE inline
#endif

namespace strix::moe {

// B17 dedup128 has different rounding for one slot and a shared expert.
// Keep the two block updates distinct even when evaluating one token at a time.
template<bool Shared>
struct ExpertRowDot {
    ExpertRowPack::Row row;
    const float* input;

    STRIX_ROW_DOT_INLINE float operator()(std::size_t b, float partial) const {
        const auto w = row.take(b);
        const float scale = weight::scalar_float::e8m0(w.scale);
        using weight::scalar_float::e2m1;
        float dot = 0.0f;
        for (unsigned g = 0; g < 16; g += 4) {
            const auto* q = w.codes + g;
            const auto* x = input + b * 32 + g;
            if constexpr (Shared) {
                dot = e2m1(q[3]) * x[3];
                for (int i = 2; i >= 0; --i) dot = fmaf(e2m1(q[i]), x[i], dot);
                for (int i = 3; i >= 0; --i) dot = fmaf(e2m1(q[i] >> 4), x[16 + i], dot);
                partial = fmaf(dot, scale, partial);
            } else {
                for (int i = 0; i < 4; ++i) dot = fmaf(e2m1(q[i]), x[i], dot);
                for (int i = 0; i < 4; ++i) dot = fmaf(e2m1(q[i] >> 4), x[16 + i], dot);
            }
        }
        if constexpr (Shared) return partial;
        else return partial + dot * scale;
    }
};

STRIX_ROW_DOT_INLINE float expert_row_activation(float v, float clamp) {
    if (clamp >= 0.f) {
        v = fmaxf(v, 0.f);
        if (clamp > 0.f) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

} // namespace strix::moe

#undef STRIX_ROW_DOT_INLINE
