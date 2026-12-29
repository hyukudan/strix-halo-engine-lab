#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::weight {

// GGUF may pad a logical tensor with trailing singleton dimensions.
inline bool rank_at_most(const std::vector<std::uint64_t>& d, std::size_t r) {
    if (d.size() < r) return false;
    for (std::size_t i = r; i < d.size(); ++i)
        if (d[i] != 1) return false;
    return true;
}

} // namespace strix::weight
