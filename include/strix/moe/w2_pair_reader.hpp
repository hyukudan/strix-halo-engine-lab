#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_W2_READER_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_W2_READER_INLINE inline
#endif

namespace strix::moe {

// Caller admits the full 512-expert, 4096-input, 768-output pair pack.
struct W2PairReader {
    static constexpr unsigned blocks = 128, width = 768, count = 512 * blocks * width;
    const std::uint8_t *planes;
    unsigned expert, row;

    struct Block {
        std::uint8_t scale;
        std::uint32_t w0, w1, w2, w3;
    };

    STRIX_W2_READER_INLINE static std::uint32_t word(const std::uint8_t *p) {
        return std::uint32_t(p[0]) | (std::uint32_t(p[width]) << 8) |
               (std::uint32_t(p[2 * width]) << 16) | (std::uint32_t(p[3 * width]) << 24);
    }

    STRIX_W2_READER_INLINE Block take(unsigned b) const {
        const unsigned u = expert * blocks + b;
        const auto *p = planes + 16 * u * width + row;
        return {planes[16 * count + u * width + row], word(p), word(p + 4 * width),
                word(p + 8 * width), word(p + 12 * width)};
    }
};

} // namespace strix::moe

#undef STRIX_W2_READER_INLINE
