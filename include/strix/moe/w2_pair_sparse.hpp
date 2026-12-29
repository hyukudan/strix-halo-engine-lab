#pragma once

#include <strix/moe/mxfp4_soa.hpp>
#include <vector>

namespace strix::moe {

// One expert. Input B17 is [output][block][exponent, 16 split-half bytes].
// Output codes [block][pair][output], exponents [block][output].
struct W2PairPlanes {
    std::vector<std::uint8_t> codes, exponents;
};

inline W2PairPlanes pack_w2_pairs(std::span<const std::uint8_t> b17,
                                 std::size_t width, std::size_t mid) {
    const auto layout = make_mxfp4_soa_layout(width, mid);
    if (!width || b17.size() != layout.b17_bytes)
        throw std::invalid_argument("W2 pair B17 size mismatch");
    W2PairPlanes p;
    p.codes.resize(layout.codes_bytes);
    p.exponents.resize(layout.total_blocks);
    for (std::size_t r = 0; r < width; ++r) {
        for (std::size_t b = 0; b < layout.blocks_per_row; ++b) {
            const auto offset = (r * layout.blocks_per_row + b) * 17;
            if (b17[offset] == 255)
                throw std::invalid_argument("W2 pair requires finite E8M0 scales");
            p.exponents[b * width + r] = b17[offset];
            for (unsigned j = 0; j < 16; ++j)
                p.codes[(b * 16 + j) * width + r] = b17[offset + 1 + j];
        }
    }
    return p;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_W2_HD __host__ __device__
#else
#define STRIX_W2_HD
#endif

template<unsigned M>
STRIX_W2_HD inline bool w2_pair_dense(unsigned count, unsigned cutoff) {
    return M > 1 && count > cutoff;
}

// Cutoff in live bytes per MX block. Single-row decode always skips dead pairs.
template<unsigned M>
STRIX_W2_HD inline unsigned w2_pair_mask(const float* x, std::size_t mid,
                                        unsigned cutoff = 12) {
    static_assert(M > 0);
    unsigned mask = 0, count = 0;
    for (unsigned j = 0; j < 16; ++j) {
        bool live = false;
        for (unsigned m = 0; m < M; ++m) {
            const auto i = m * mid + j;
            live |= x[i] != 0.f || x[i + 16] != 0.f;
        }
        mask |= unsigned(live) << j;
        count += unsigned(live);
        if (w2_pair_dense<M>(count, cutoff)) return 0xffffU;
    }
    return mask;
}
#undef STRIX_W2_HD

} // namespace strix::moe
