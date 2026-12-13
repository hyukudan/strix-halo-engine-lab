#pragma once

#include <cfenv>
#include <cfloat>
#include <limits>

namespace strix::core::a8g32 {

inline bool binary32_rne() noexcept {
    return std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24 &&
           FLT_EVAL_METHOD == 0 && std::fegetround() == FE_TONEAREST;
}

inline bool gradual_underflow() noexcept {
    volatile float tiny = std::numeric_limits<float>::denorm_min(), two = 2.0F;
    volatile float normal = std::numeric_limits<float>::min(), half = 0.5F;
    return normal * half != 0 && tiny * two != 0;
}

}  // namespace strix::core::a8g32
