#pragma once

#include "strix/weight/formats/scalar_float.hpp"

namespace strix::core::row_transforms {

// Shared by the dense epilogue and both screens. A softcapped binding
// requires monotonicity on BF16 inputs (the screened-head device gate).
__device__ __forceinline__ float bf16_softcap(float y, float cap) {
    const float value = weight::scalar_float::bf16_round(y);
    return isfinite(value) ? __fmul_rn(cap, tanhf(__fdiv_rn(value, cap))) : value;
}

}  // namespace strix::core::row_transforms
