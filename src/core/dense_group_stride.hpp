#pragma once

#include <cstdint>

namespace strix::core {

// Each token row holds consecutive group slices. Strides are in elements.
constexpr bool dense_group_stride_fits(std::uint32_t stride, std::uint32_t width, std::uint32_t groups) {
    return groups != 0 && width != 0 && std::uint64_t{width} * groups <= stride;
}

}  // namespace strix::core
