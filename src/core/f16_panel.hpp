#pragma once
// K16 panels shared by row-staged WMMA and dense attention. A split activation
// keeps its residual as an independent FP16 plane scaled by 2^11.
#include <cstddef>
#include <cstdint>

namespace strix::core::f16_tile_gemm::panel {

inline constexpr float kLoScale = 2048.0F;

#if defined(__HIPCC__)
#define STRIX_PANEL_HD __host__ __device__
#else
#define STRIX_PANEL_HD
#endif

// Two 16-byte chunks per row, opposite order in consecutive groups of four
// rows. Eight consecutive lanes hit disjoint sets of four LDS banks.
template <bool Swizzle>
STRIX_PANEL_HD constexpr unsigned lds_offset(unsigned row, unsigned half) {
    return 16U * row + 8U * (Swizzle ? half ^ ((row / 4U) & 1U) : half);
}

#undef STRIX_PANEL_HD

#if defined(__HIPCC__)
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Vec4 = unsigned __attribute__((ext_vector_type(4)));

__device__ inline void put(_Float16* out, std::size_t idx, float v, std::size_t plane) {
    const _Float16 hi = static_cast<_Float16>(v);
    out[idx] = hi;
    if (plane) out[idx + plane] = static_cast<_Float16>((v - static_cast<float>(hi)) * kLoScale);
}
#endif

}  // namespace strix::core::f16_tile_gemm::panel
