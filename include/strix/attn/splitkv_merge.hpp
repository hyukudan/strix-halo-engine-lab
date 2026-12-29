#pragma once

#include <cmath>

namespace strix::attn {

// Each column folds live splits in ascending order. Empty splits leave
// both their coefficient and numerator storage unspecified.
template <unsigned HeadDim>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float merge_splitkv_column(const float* mass, const float* coeff, const float* column, unsigned splits) {
    float gl = 0.0f;
    float go = 0.0f;
    for (unsigned s = 0U; s < splits; ++s) {
        const float ls = mass[s];
        if (ls > 0.0f) {
            const float sc = coeff[s];
            gl += ls * sc;
            go = fmaf(column[s * HeadDim], sc, go);
        }
    }
    return go / gl;
}

}  // namespace strix::attn
