#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::device {

// One submission borrows a fixed host allocation through its completion
// fence. Write descriptors directly into these disjoint ranges, then reuse
// the same allocation for the next submission.
class TransferArena {
public:
    static constexpr std::size_t alignment = 256U;
    TransferArena(void* data, std::size_t bytes) : next_(data), available_(bytes) {}

    template<class T>
    [[nodiscard]] std::span<T> take(std::size_t count) {
        static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= alignment);
        if (!count) return {};
        if (!next_ || count > available_ / sizeof(T)) throw std::length_error("transfer staging capacity");
        const auto bytes = count * sizeof(T);
        auto* result = static_cast<T*>(std::align(alignment, bytes, next_, available_));
        if (!result) throw std::length_error("transfer staging alignment");
        std::uninitialized_default_construct_n(result, count);
        next_ = static_cast<void*>(result + count);
        available_ -= bytes;
        return {result, count};
    }

private:
    void* next_;
    std::size_t available_;
};

}  // namespace strix::device
