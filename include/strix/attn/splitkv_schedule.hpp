#pragma once

namespace strix::attn {

// Single-row decode. Both graph stages read the replayed position and pack
// heads with the same live stride inside the fixed 32-split allocation.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr unsigned decode_splits(unsigned length) {
    return length <= 256U ? 4U : length <= 512U ? 8U : length <= 1024U ? 16U : 32U;
}

inline constexpr unsigned append_threads(unsigned index_dim) {
    return index_dim == 0U ? 64U : 96U;
}

}  // namespace strix::attn
