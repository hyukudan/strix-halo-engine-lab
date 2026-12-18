#pragma once

#include "strix/moe/slot_capacity.hpp"

#include <cmath>
#include <cstdint>

namespace strix::moe_core {

// Scalar raw-dot merge for both known rows and the prompt fallback. Stage
// exactly the live slots, then preserve the ordered FP32 chain from +0.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float ordered_slot_sum(const float* raw, const float* weights, std::uint32_t hidden,
                       std::uint32_t column, std::uint32_t top_k) noexcept {
    // Host admission checks the extent. Fail the finite scan if a malformed
    // width nevertheless reaches this primitive.
    if (!top_k || top_k > moe::kMaxExpandedTopK || column >= hidden)
        return __builtin_bit_cast(float, std::uint32_t{0x7fc00000U});
    float dots[moe::kMaxExpandedTopK];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (std::uint32_t slot = 0; slot < moe::kMaxExpandedTopK; ++slot)
        if (slot < top_k) dots[slot] = raw[static_cast<std::uint64_t>(slot) * hidden + column];
    float current = 0.0F;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (std::uint32_t slot = 0; slot < moe::kMaxExpandedTopK; ++slot) if (slot < top_k) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(current) : "s"(weights[slot]), "v"(dots[slot]));
#else
        current = std::fma(weights[slot], dots[slot], current);
#endif
    }
    return current;
}

}  // namespace strix::moe_core
