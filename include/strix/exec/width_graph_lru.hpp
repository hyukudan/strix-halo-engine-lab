#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "strix/exec/route_counters.hpp"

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

// Lookup counts of one cache. A recapture is a miss on a key this cache evicted
// for room earlier (capacity-driven); a miss on a never-seen or invalidated key is
// cold. Only recaptures say that a larger limit would avoid a capture.
struct WidthGraphLruStats {
    std::uint64_t hits = 0U, misses = 0U, evictions = 0U, recaptures = 0U;
};

// Fixed storage and stable indices. Only the order moves on a hit. The owner
// retires work before reuse; evicting a key destroys its programs before recording
// a replacement. All widths reference the owner's shared scratch. Telemetry only
// observes: it never changes which key is kept or evicted.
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

    // An installed-only replay is a use. A failed probe never reserves a
    // slot or evicts a prewarmed binding.
    [[nodiscard]] Programs* find(const Key& key) noexcept {
        for (std::size_t rank = 0; rank < size_; ++rank) {
            auto& entry = *entries_[order_[rank]];
            if (entry.key == key) {
                ++stats_.hits;
                promote(rank);
                return &entry.programs;
            }
        }
        return nullptr;
    }

    // Only at a retired owner boundary. Keep addresses and MRU order stable
    // across budget changes, including pressure on a multi-stage program.
    void resize_limit(std::size_t limit) noexcept {
        limit_ = std::clamp(limit, std::size_t{1U}, Capacity);
        while (size_ > limit_) {
            auto& slot = entries_[order_[--size_]];
            remember_evicted(slot->key);
            slot.reset();
        }
    }

    Programs& touch(const Key& key) {
        if (auto* hit = find(key)) return *hit;
        auto rank = size_;
        ++stats_.misses;
        forget_evicted(key);
        if (size_ < limit_) {
            // First free index: erase_if may leave holes below size_.
            std::size_t index = 0U;
            while (entries_[index]) ++index;
            order_[rank] = index;
            ++size_;
        } else {
            --rank;
            remember_evicted(entries_[order_[rank]]->key);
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

    // Invalidation, not pressure: a later miss on a cleared key is cold.
    void clear() noexcept {
        for (auto& entry : entries_) entry.reset();
        for (auto& key : evicted_) key.reset();
        size_ = 0U;
    }

    // Drop only the matching keys (their programs are destroyed); the others keep their programs and LRU order.
    // The owner retires submissions first, as for clear().
    template <class Predicate>
    std::size_t erase_if(Predicate matches) noexcept {
        std::size_t kept = 0U;
        const auto size = size_;
        for (std::size_t rank = 0U; rank < size; ++rank) {
            auto& entry = entries_[order_[rank]];
            if (matches(std::as_const(entry->key))) entry.reset();
            else order_[kept++] = order_[rank];
        }
        for (auto& key : evicted_)
            if (key && matches(std::as_const(*key))) key.reset();
        size_ = kept;
        return size - kept;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t limit() const noexcept { return limit_; }
    [[nodiscard]] const WidthGraphLruStats& stats() const noexcept { return stats_; }

private:
    struct Entry {
        explicit Entry(const Key& value) noexcept : key(value) {}
        Key key;
        Programs programs{};
    };

    void remember_evicted(const Key& key) noexcept {
        ++stats_.evictions;
        record_graph_eviction();
        evicted_[next_evicted_].emplace(key);
        next_evicted_ = (next_evicted_ + 1U) % Capacity;
    }

    void forget_evicted(const Key& key) noexcept {
        for (auto& evicted : evicted_) {
            if (evicted && *evicted == key) {
                evicted.reset();
                ++stats_.recaptures;
                record_graph_recapture();
                return;
            }
        }
    }

    void promote(std::size_t rank) noexcept {
        const auto at = static_cast<std::ptrdiff_t>(rank);
        std::rotate(order_.begin(), order_.begin() + at, order_.begin() + at + 1);
    }

    std::array<std::optional<Entry>, Capacity> entries_{};
    std::array<std::size_t, Capacity> order_{};
    std::size_t limit_;
    std::size_t size_ = 0U;
    // The most recent Capacity evicted keys (a ring), to classify the next miss.
    std::array<std::optional<Key>, Capacity> evicted_{};
    std::size_t next_evicted_ = 0U;
    WidthGraphLruStats stats_{};
};

}  // namespace strix::exec
