#pragma once

#include <cmath>
#include <cstdint>

namespace strix::moe_core {

inline constexpr std::uint32_t invalid_route = 1U;
inline constexpr std::uint32_t graph_invalid_route = 16U;

#if defined(__HIPCC__)
__host__ __device__
#endif
inline std::uint32_t route_slot_status(std::uint32_t index, float weight, std::uint32_t experts) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const bool finite = __builtin_isfinite(weight);
#else
    const bool finite = std::isfinite(weight);
#endif
    // Each slot contributes independently, including repeated expert IDs.
    return index >= experts || !finite ? invalid_route : 0U;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline std::uint32_t route_row_status(const std::uint32_t* indices, const float* weights,
    std::uint32_t slots, std::uint32_t experts) noexcept {
    std::uint32_t status = 0U;
    for (std::uint32_t slot = 0; slot < slots; ++slot)
        status |= route_slot_status(indices[slot], weights[slot], experts);
    return status;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr std::uint64_t route_status_offset(std::uint64_t slots) noexcept {
    // The existing Q4K A8 status binding requires 16-byte alignment.
    return (slots * sizeof(std::uint32_t) + 15U) & ~std::uint64_t{15U};
}
inline constexpr std::uint64_t route_status_bytes = sizeof(std::uint32_t);

inline constexpr bool serial_route_validation(bool requested, bool parallel,
    std::uint32_t rows, std::uint32_t concurrency) noexcept {
    return requested && parallel && rows == 1U && concurrency == 1U;
}

}  // namespace strix::moe_core
