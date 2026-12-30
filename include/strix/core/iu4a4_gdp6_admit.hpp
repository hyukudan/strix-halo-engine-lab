#pragma once

#include <cstdint>

namespace strix::core::iu4a4_gdp6 {

inline constexpr unsigned kConvKernelSize = 4U;

[[nodiscard]] constexpr bool admits_heads(
    unsigned heads, unsigned k = 128U, unsigned v = 64U, unsigned r = 3U) noexcept {
    if ((heads != 12U && heads != 20U && heads != 24U && heads != 40U) || !k || !v || !r)
        return false;
    // Bound each factor before multiplying. Only beta/alpha may share a tile.
    const auto channels = std::uint64_t{k} + v + 1U;
    const auto copies = std::uint64_t{r} + 1U;
    return channels <= 0xffffffffU / (heads ? heads : 1U) / copies &&
           heads * k % 16U == 0U && heads * v % 16U == 0U && heads * copies % 16U == 0U;
}

[[nodiscard]] constexpr bool admits(
    unsigned local_heads, unsigned qk_head_dim, unsigned v_head_dim,
    unsigned reflections, unsigned conv_kernel_size) noexcept {
    return qk_head_dim == 128U && v_head_dim == 64U &&
           reflections == 3U && conv_kernel_size == kConvKernelSize &&
           admits_heads(local_heads, qk_head_dim, v_head_dim, reflections);
}

}  // namespace strix::core::iu4a4_gdp6
