#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace strix::tier {

// Read the service's mapped directory directly. A second slot map would
// need invalidation on every prefill eviction, promotion and reset.
struct RouteDirectory {
    const std::int32_t* slots;
    static_assert(std::atomic_ref<const std::int32_t>::is_always_lock_free);
    std::int32_t lookup(unsigned key) const noexcept {
        return std::atomic_ref<const std::int32_t>(slots[key]).load(std::memory_order_acquire);
    }
};

template<unsigned Capacity, unsigned Domain = 384>
struct StackRouteSet {
    std::array<unsigned, Capacity> ids{};
    std::array<std::uint64_t, (Domain + 63) / 64> seen{};
    unsigned size = 0;
    bool insert(unsigned id) {
        if (id >= Domain) return false;
        const auto mask = std::uint64_t{1} << (id % 64);
        if (seen[id / 64] & mask) return true;
        if (size == Capacity) return false;
        seen[id / 64] |= mask;
        ids[size++] = id;
        return true;
    }
};

// The first missing layer owns the record through the pass retirement edge.
struct alignas(64) BailoutMailbox {
    std::uint64_t miss_mask;
    unsigned layer;
    std::uint8_t misses[40];
};
static_assert(sizeof(BailoutMailbox) == 64);
}
