#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::session {

// Owns physical KV blocks for one backend allocation domain. A lane holds
// block indices in logical order. The backend serializes reuse with its readers.
template <class Allocation>
class KvBlockPool {
public:
    void set_capacity(std::size_t blocks) {
        if (!blocks_.empty()) throw std::logic_error("KV block pool already in use");
        free_.reserve(blocks);
        capacity_ = blocks;
    }

    template <class Allocate>
    std::size_t acquire(Allocate&& allocate) {
        if (!free_.empty()) {
            const auto index = free_.back();
            free_.pop_back();
            return index;
        }
        if (blocks_.size() == capacity_) throw std::runtime_error("KV block pool exhausted");
        blocks_.push_back(std::forward<Allocate>(allocate)());
        return blocks_.size() - 1U;
    }

    void release(std::size_t block) noexcept { free_.push_back(block); }
    [[nodiscard]] const Allocation& operator[](std::size_t block) const noexcept { return blocks_[block]; }

private:
    std::vector<Allocation> blocks_;
    std::vector<std::size_t> free_;
    std::size_t capacity_ = 0;
};

}  // namespace strix::session
