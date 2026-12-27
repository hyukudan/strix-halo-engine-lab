#pragma once

namespace strix::attn {
// Zero-based absolute query position. Recompute on replay in both passes.
// Experimental thresholds apply to visible keys, even after ring wrap.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned causal_parts(unsigned pos, unsigned window) {
    const unsigned length = window && pos >= window ? window : pos + 1U;
    return length <= 512 ? 4U : length <= 2048 ? 8U : length <= 8192 ? 16U : 32U;
}

struct CausalRange {
    unsigned first, last;  // Inclusive. Empty when first > last.
};

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr CausalRange causal_range(unsigned first, unsigned last, unsigned parts, unsigned part) {
    const unsigned span=(last-first+parts)/parts;
    first+=part*span;
    return {first, first+span-1<last ? first+span-1 : last};
}
}  // namespace strix::attn
