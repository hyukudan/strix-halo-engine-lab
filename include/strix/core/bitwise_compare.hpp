#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::core {

struct ByteComparison {
    std::uint64_t left, right;
    std::size_t first, size; // first == size iff every byte matches
};

// FNV-1a fingerprints for logs. Equality is decided by the actual bytes.
inline ByteComparison compare_bytes(const void *lhs, const void *rhs, std::size_t size) noexcept {
    constexpr std::uint64_t basis = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    const auto *a = static_cast<const unsigned char *>(lhs);
    const auto *b = static_cast<const unsigned char *>(rhs);
    ByteComparison result{basis, basis, size, size};
    for (std::size_t i = 0; i < size; ++i) {
        result.left = (result.left ^ a[i]) * prime;
        result.right = (result.right ^ b[i]) * prime;
        if (result.first == size && a[i] != b[i]) result.first = i;
    }
    return result;
}

} // namespace strix::core
