#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace strix::weight {

// An equal byte count alone does not identify a rank's rows. The order names
// the storage permutation and packing used by the loader, including tail blocks.
enum class ShardAxis { replicated, experts, rows, columns };

struct ShardLayout {
    ShardAxis axis = ShardAxis::replicated;
    std::uint32_t world = 1, rank = 0;
    std::string_view order;
    constexpr bool operator==(const ShardLayout&) const noexcept = default;
};

struct BorrowedShard {
    const void* data;
    std::uint64_t bytes;
    ShardLayout layout;

    // A planning-only entry can have no pointer. It never binds at run time.
    [[nodiscard]] bool matches(std::uint64_t count, const ShardLayout& wanted) const noexcept {
        return bytes == count && layout == wanted;
    }
    [[nodiscard]] const void* borrow(std::uint64_t count, const ShardLayout& wanted) const noexcept {
        return matches(count, wanted) ? data : nullptr;
    }
};

using BorrowedShards = std::map<std::string, BorrowedShard>;

}  // namespace strix::weight
