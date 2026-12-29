#pragma once
// Predicate subset from 005403dbbc6. Keep the bit tests valid under fast math.
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ASPV_HD __host__ __device__ __forceinline__
#else
#define STRIX_ASPV_HD inline
#endif

namespace strix::attn_core::alpha_skip_pv {
inline constexpr std::uint32_t kF32NegInfBits = 0xff800000U;

STRIX_ASPV_HD std::uint32_t f32_to_bits(float x) noexcept {
    std::uint32_t u = 0U;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    u = static_cast<std::uint32_t>(__float_as_uint(x));
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    return u;
}

STRIX_ASPV_HD bool is_f32_neg_inf(float x) noexcept {
    return f32_to_bits(x) == kF32NegInfBits;
}

STRIX_ASPV_HD bool is_f32_nan(float x) noexcept {
    const std::uint32_t u = f32_to_bits(x);
    return ((u & 0x7f800000U) == 0x7f800000U) && ((u & 0x007fffffU) != 0U);
}

STRIX_ASPV_HD bool lane_is_alpha_one_skip(float m_old, float tile_max) noexcept {
    if (is_f32_neg_inf(tile_max)) {
        return true;
    }
    if (is_f32_neg_inf(m_old) || is_f32_nan(m_old) || is_f32_nan(tile_max)) {
        return false;
    }
    return tile_max <= m_old;
}

STRIX_ASPV_HD bool finite(float x) noexcept {
    return (f32_to_bits(x) & 0x7f800000U) != 0x7f800000U;
}

STRIX_ASPV_HD bool can_skip_alpha(float m_max, float score) noexcept {
    return finite(m_max) && finite(score) && lane_is_alpha_one_skip(m_max, score);
}
}  // namespace strix::attn_core::alpha_skip_pv

#undef STRIX_ASPV_HD
