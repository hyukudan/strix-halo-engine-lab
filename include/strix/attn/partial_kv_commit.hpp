#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::attn {

// A stage may omit a dead prefix of a producer's overlay. Never publish its
// tags, even transiently. A full-stream checkpoint is possible only once all
// holes have fallen out of the live rings. Ordinary transactions allocate nothing.
class PartialKvCommit {
    std::vector<unsigned> first_;
    std::uint64_t complete_at_ = 0;
public:
    struct Range { unsigned first, rows; };
    void omit(std::size_t owner, unsigned rows, std::uint64_t complete_at) {
        if (!rows) return;
        if (owner >= first_.size()) first_.resize(owner + 1);
        first_[owner] = rows;
        complete_at_ = std::max(complete_at_, complete_at);
    }
    [[nodiscard]] Range range(std::size_t owner, unsigned committed) const noexcept {
        const auto first = owner < first_.size() ? std::min(first_[owner], committed) : 0U;
        return {first, committed - first};
    }
    [[nodiscard]] std::uint64_t complete_at() const noexcept { return complete_at_; }
};
} // namespace strix::attn
