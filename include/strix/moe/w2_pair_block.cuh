#pragma once

#if defined(__HIPCC__)
#include <strix/moe/sparse_w2_hip.cuh>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <strix/moe/w2_pair_sparse.hpp>
#include <strix/env_flags.hpp>

namespace strix::moe {

// Bind only after packing. Rows are compacted by expert, x[M][mid], y[M][width].
inline bool use_w2_pair_sparse() { return envcfg::nano_w2_pair_sparse(); }

namespace w2_pair_detail {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_W2_INLINE __device__ __forceinline__
#else
#define STRIX_W2_INLINE inline
#endif

// Resident row-major B17 and SoA both store split-half pairs contiguously.
STRIX_W2_INLINE std::uint8_t load_pairs(std::uint8_t* dst, const std::uint8_t* codes,
                                        const std::uint8_t* exps, std::size_t idx, unsigned mask) {
    const auto* src = codes + (exps ? idx*16 : idx*17 + 1);
    if (mask == 0xffffU) {
        for (unsigned j = 0; j < 16; ++j) dst[j] = src[j];
    } else {
        for (unsigned j = 0; j < 16; ++j)
            dst[j] = (mask & (1U << j)) ? src[j] : 0;
    }
    return exps ? exps[idx] : src[-1];
}

STRIX_W2_INLINE float value(std::uint8_t code) {
#if defined(__HIPCC__)
    return sparse_w2_hip_detail::decode_e2m1(code);
#elif defined(__CUDACC__)
    const float v = float((0xc8643210U >> ((code & 7U) * 4)) & 15U) * .5f;
    return code & 8U ? -v : v;
#else
    return e2m1_nibble_to_fp32(code);
#endif
}

// Preserve the dense dot32 order: four lows, four highs, scale once.
// Accumulators start at positive zero. Packed scales are finite.
template<unsigned M, bool Dense>
STRIX_W2_INLINE void block(const std::uint8_t* codes, std::size_t width,
                           std::uint8_t exponent, const float* x, std::size_t mid,
                           unsigned mask, float (&sum)[M]) {
    float dot[M] = {};
    for (unsigned q = 0; q < 16; q += 4) {
        std::uint8_t bytes[4] = {};
        for (unsigned j = 0; j < 4; ++j)
            if (Dense || (mask & (1U << (q+j))))
                bytes[j] = codes[(q+j)*width];
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned j = 0; j < 4; ++j) {
                if (!Dense && !(mask & (1U << (q+j)))) continue;
                const float w = value(static_cast<std::uint8_t>(bytes[j] >> (4*half)));
                for (unsigned m = 0; m < M; ++m)
                    dot[m] = fmaf(w, x[m*mid + half*16 + q+j], dot[m]);
            }
        }
    }
#if defined(__HIPCC__)
    const float scale = sparse_w2_hip_detail::decode_e8m0(exponent);
#elif defined(__CUDACC__)
    const float scale = __uint_as_float(exponent ? unsigned(exponent) << 23 : 0x00400000U);
#else
    const float scale = e8m0_to_fp32(exponent);
#endif
    for (unsigned m = 0; m < M; ++m) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        sum[m] += __fmul_rn(dot[m], scale);
#else
        const volatile float scaled = dot[m] * scale;
        sum[m] += scaled;
#endif
    }
}
#undef STRIX_W2_INLINE
} // namespace w2_pair_detail

} // namespace strix::moe
