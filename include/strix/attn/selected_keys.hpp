#pragma once

#include <cstddef>

namespace strix::attn {

struct SelectedKeys {
    const unsigned *ids;
    unsigned size;
};

// The producer supplies valid causal IDs. Padding never participates in softmax.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr SelectedKeys selected_keys(const unsigned *ids, const unsigned *count,
                                            unsigned token, unsigned stride) {
    const unsigned n = count ? count[token] : stride;
    return {ids + std::size_t(token) * stride, n < stride ? n : stride};
}

} // namespace strix::attn
