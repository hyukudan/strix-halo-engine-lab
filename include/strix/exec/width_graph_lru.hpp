#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace strix::exec {

inline constexpr std::size_t kWidthGraphCacheEntries = 8U;

template <class Descriptor>
[[nodiscard]] constexpr std::size_t width_graph_descriptor_bytes(std::size_t capacity = 1U) noexcept {
    return capacity * sizeof(Descriptor);
}

enum class WidthGraphKind : std::uint8_t { decode, verify, cohort };

struct WidthGraphShape {
    WidthGraphKind kind;
    std::uint32_t rows;
    std::uint32_t lanes;
    // Zero when the tile geometry is derived from rows and the capture binding.
    std::uint32_t tiles = 0U;
    bool operator==(const WidthGraphShape&) const = default;
};

// Fixed storage and stable indices. Only the order moves on a hit. The owner
// retires work before reuse; evicting a key destroys its programs before recording
// a replacement. All widths reference the owner's shared scratch.
template <class Key, class Programs, std::size_t Capacity>
class WidthGraphLru {
    static_assert(Capacity > 0U);
    static_assert(std::is_nothrow_copy_constructible_v<Key> &&
                  std::is_nothrow_default_constructible_v<Programs>);

public:
    explicit WidthGraphLru(std::size_t limit = Capacity) noexcept
        : limit_(std::clamp(limit, std::size_t{1U}, Capacity)) {}

    // The owner retires submissions before dropping captured programs.
    void reset_limit(std::size_t limit) noexcept {
        clear();
        limit_ = std::clamp(limit, std::size_t{1U}, Capacity);
    }

    Programs& touch(const Key& key) {
        std::size_t rank = 0U;
        for (; rank < size_; ++rank) {
            auto& entry = *entries_[order_[rank]];
            if (entry.key == key) {
                promote(rank);
                return entry.programs;
            }
        }
        if (size_ < limit_) {
            order_[rank] = size_;
            ++size_;
        } else {
            --rank;
        }
        auto& slot = entries_[order_[rank]];
        auto& entry = slot.emplace(key);
        promote(rank);
        return entry.programs;
    }

    template <class Predicate>
    [[nodiscard]] const Programs* most_recent_if(Predicate matches) const {
        for (std::size_t rank = 0; rank < size_; ++rank) {
            const auto& entry = *entries_[order_[rank]];
            if (matches(entry.key)) return &entry.programs;
        }
        return nullptr;
    }

    void clear() noexcept {
        for (auto& entry : entries_) entry.reset();
        size_ = 0U;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    struct Entry {
        explicit Entry(const Key& value) noexcept : key(value) {}
        Key key;
        Programs programs{};
    };

    void promote(std::size_t rank) noexcept {
        const auto at = static_cast<std::ptrdiff_t>(rank);
        std::rotate(order_.begin(), order_.begin() + at, order_.begin() + at + 1);
    }

    std::array<std::optional<Entry>, Capacity> entries_{};
    std::array<std::size_t, Capacity> order_{};
    std::size_t limit_;
    std::size_t size_ = 0U;
};

}  // namespace strix::exec
