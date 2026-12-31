#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_EP2_HD __host__ __device__
#else
#define STRIX_EP2_HD
#endif

namespace strix::core {

inline constexpr unsigned kEpMaxGraphT = 8U;

// Whole-round capture includes argmax. A sharded head synchronizes the stream
// and exchanges winners on the host, so it needs a separate graph boundary.
[[nodiscard]] constexpr bool can_capture_multislot_round(unsigned world) noexcept {
    return world == 1U;
}

struct Ep2GraphCacheKey {
    unsigned t;
    unsigned rank;
    unsigned active_c;
    unsigned mode; // Capture variant independent of snapshot policy.
    bool fp16_state;
    std::uint64_t buffer_epoch;
    bool router_q8_flag;
    unsigned snapshot_mode = 0;
    std::uintptr_t buffer_binding = 0; // Binding identity, paired with buffer_epoch.

    [[nodiscard]] STRIX_EP2_HD constexpr bool valid() const noexcept {
        return t >= 1U && t <= kEpMaxGraphT &&
               rank < 2U && active_c != 0U;
    }

    STRIX_EP2_HD constexpr bool operator==(const Ep2GraphCacheKey&) const noexcept = default;
};

// Single owner, with graph storage indexed by the returned slot. Advance the
// epoch whenever any captured binding changes (including address reuse).
// Clear before reusing an epoch. Always look up again before replay.
template <std::size_t Capacity>
class Ep2GraphCacheTable {
    static_assert(Capacity > 0, "Graph cache needs at least one slot");

public:
    static constexpr std::size_t npos = Capacity;

    [[nodiscard]] STRIX_EP2_HD constexpr std::size_t
    find(const Ep2GraphCacheKey& key) const noexcept {
        if (key.valid()) {
            for (std::size_t i = 0; i < size_; ++i) {
                if (keys_[i] == key) return i;
            }
        }
        return npos;
    }

    // Call with a completed capture on a miss. Replace the corresponding
    // graph before any further lookup, retiring the old graph safely.
    // Duplicate inserts preserve FIFO order. Invalid keys never evict.
    [[nodiscard]] STRIX_EP2_HD constexpr std::size_t
    insert(Ep2GraphCacheKey key) noexcept {
        if (!key.valid()) return npos;
        const auto hit = find(key);
        if (hit != npos) return hit;
        const auto slot = next_;
        keys_[slot] = key;
        if (size_ < Capacity) ++size_;
        next_ = slot + 1 == Capacity ? 0 : slot + 1;
        return slot;
    }

    STRIX_EP2_HD constexpr void clear() noexcept {
        size_ = 0;
        next_ = 0;
    }

private:
    Ep2GraphCacheKey keys_[Capacity]{};
    std::size_t size_{};
    std::size_t next_{};
};

} // namespace strix::core

#undef STRIX_EP2_HD
