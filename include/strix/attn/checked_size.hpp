#pragma once
#include <cstddef>
#include <limits>

namespace strix::attn::detail {
constexpr bool multiply(std::size_t &size, std::size_t factor) {
    if (factor && size > std::numeric_limits<std::size_t>::max() / factor)
        return false;
    size *= factor;
    return true;
}
constexpr bool add(std::size_t &size, std::size_t amount) {
    if (amount > std::numeric_limits<std::size_t>::max() - size)
        return false;
    size += amount;
    return true;
}
} // namespace strix::attn::detail
