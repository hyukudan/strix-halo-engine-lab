#pragma once

#include <strix/moe/expert_row_pack.hpp>
#include <strix/weight/formats/scalar_float.hpp>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROW_DOT_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROW_DOT_INLINE inline
#endif

namespace strix::moe {

STRIX_ROW_DOT_INLINE float expert_row_e2m1(unsigned code) {
    static constexpr float lut[16] = {
        0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
    };
    return lut[code & 15U];
}

template<unsigned N>
struct ExpertRowSums {
    float value[N];

    STRIX_ROW_DOT_INLINE ExpertRowSums operator+(const ExpertRowSums& rhs) const {
        ExpertRowSums result;
        for (unsigned t = 0; t < N; ++t) result.value[t] = value[t] + rhs.value[t];
        return result;
    }
};

// B17 dedup128 rounds once per group for shared experts and once per
// block for singletons. Decode each group before visiting its consumers.
template<bool Shared, unsigned N = 1>
struct ExpertRowDot {
    ExpertRowPack::Row row;
    const float* input[N];
    unsigned count = N;

    STRIX_ROW_DOT_INLINE ExpertRowSums<N> operator()(std::size_t b, ExpertRowSums<N> partial) const {
        const auto w = row.take(b);
        const float scale = weight::scalar_float::e8m0(w.scale);
        // Copy the entire code vector without aliasing byte storage.
        // The W1 device image and every expert stride are 16-byte aligned.
#if defined(__HIP_DEVICE_COMPILE__)
        using Codes = std::uint8_t __attribute__((ext_vector_type(16)));
        Codes codes;
        __builtin_memcpy(&codes, __builtin_assume_aligned(w.codes, 16), sizeof codes);
#else
        alignas(16) std::uint8_t codes[16];
        memcpy(codes, w.codes, sizeof codes);
#endif
        float dot = 0.f;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned g = 0; g < 4; ++g) {
            float lo[4], hi[4];
            for (unsigned i = 0; i < 4; ++i) {
                const auto q = codes[g * 4 + i];
                lo[i] = expert_row_e2m1(q);
                hi[i] = expert_row_e2m1(q >> 4);
            }
            if constexpr (Shared) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (unsigned t = 0; t < N; ++t) {
                    if (t >= count) continue;
                    const auto* x = input[t] + b * 32 + g * 4;
                    dot = lo[3] * x[3];
                    for (int i = 2; i >= 0; --i) dot = fmaf(lo[i], x[i], dot);
                    for (int i = 3; i >= 0; --i) dot = fmaf(hi[i], x[16 + i], dot);
                    partial.value[t] = fmaf(dot, scale, partial.value[t]);
                }
            } else {
                static_assert(N == 1);
                const auto* x = input[0] + b * 32 + g * 4;
                for (unsigned i = 0; i < 4; ++i) dot = fmaf(lo[i], x[i], dot);
                for (unsigned i = 0; i < 4; ++i) dot = fmaf(hi[i], x[16 + i], dot);
            }
        }
        if constexpr (!Shared) partial.value[0] += dot * scale;
        return partial;
    }

    STRIX_ROW_DOT_INLINE float operator()(std::size_t b, float partial) const {
        static_assert(N == 1);
        return (*this)(b, ExpertRowSums<1>{{partial}}).value[0];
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
