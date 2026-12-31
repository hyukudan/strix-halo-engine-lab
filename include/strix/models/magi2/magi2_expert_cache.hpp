#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace strix::magi2 {

// O(1) scan-resistant LRU index for fixed-size per-expert host cache slots.
//
// Keys are packed `(head_index, expert_id)`. Entries are stored in a flat array
// indexed by `std::uint32_t` slot IDs linked in MRU (`head_`) to LRU (`tail_`)
// order. Because every `lookup_hit()` / `acquire_for_insert()` stamps
// `last_step = step` and moves the slot to `head_`, monotonically non-decreasing
// `step` values keep the list sorted in non-increasing `last_step` order, so
// `tail_` is always the stalest entry in O(1).
//
// Eviction is scan-resistant: when all slots are occupied, `tail_` is evicted
// only if it was not touched in `step` or `step - 1` (`step >= 2 && last_step <
// step - 1`). Otherwise `acquire_for_insert()` returns `kInvalid` so callers
// bypass the cache instead of thrashing hot experts during cyclic sweeps where
// working set exceeds RAM capacity.
class ExpertCacheIndex {
public:
    static constexpr std::uint32_t kInvalid = (std::numeric_limits<std::uint32_t>::max)();

    struct StepStats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t evictions = 0;
        std::uint64_t bypasses = 0;
    };

    static constexpr std::uint64_t pack_key(std::uint32_t head_index, std::uint32_t expert_id) noexcept {
        return (std::uint64_t{head_index} << 32U) | std::uint64_t{expert_id};
    }

    explicit ExpertCacheIndex(std::size_t capacity = 0) { reset(capacity); }

    void reset(std::size_t capacity) {
        capacity_ = (capacity > static_cast<std::size_t>(kInvalid))
                        ? static_cast<std::size_t>(kInvalid)
                        : capacity;
        entries_.assign(capacity_, Entry{});
        map_.clear();
        if (capacity_ > 0) map_.reserve(capacity_ * 2U);
        head_ = kInvalid;
        tail_ = kInvalid;
        next_free_ = 0;
        stats_ = StepStats{};
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size() const noexcept { return map_.size(); }
    const StepStats &step_stats() const noexcept { return stats_; }
    void reset_step_stats() noexcept { stats_ = StepStats{}; }

    // Look up `(head_index, expert_id)`. On hit, stamps `last_step = step`,
    // promotes the slot to MRU, increments `stats_.hits`, and returns slot ID.
    // On miss, increments `stats_.misses` and returns `kInvalid`.
    std::uint32_t lookup_hit(std::uint32_t head_index, std::uint32_t expert_id, std::uint32_t step) {
        const std::uint64_t key = pack_key(head_index, expert_id);
        const auto it = map_.find(key);
        if (it == map_.end()) {
            ++stats_.misses;
            return kInvalid;
        }
        const std::uint32_t slot = it->second;
        entries_[slot].last_step = step;
        move_to_front(slot);
        ++stats_.hits;
        return slot;
    }

    // Reserve a slot to store `(head_index, expert_id)` after a miss.
    // Returns the slot index to write into, or `kInvalid` if capacity is 0 or
    // the cache is full of recently-used entries (bypass to prevent thrashing).
    // Never evicts any entry with `last_step >= step - 1`, so `lookup_hit()` at
    // `step` pins the slot against eviction for the entire step.
    // Does not increment `hits` or `misses` (caller already called `lookup_hit`).
    std::uint32_t acquire_for_insert(std::uint32_t head_index, std::uint32_t expert_id, std::uint32_t step) {
        if (capacity_ == 0) {
            ++stats_.bypasses;
            return kInvalid;
        }
        const std::uint64_t key = pack_key(head_index, expert_id);
        if (const auto it = map_.find(key); it != map_.end()) {
            const std::uint32_t slot = it->second;
            entries_[slot].last_step = step;
            move_to_front(slot);
            return slot;
        }
        std::uint32_t slot = kInvalid;
        if (next_free_ < capacity_) {
            slot = static_cast<std::uint32_t>(next_free_++);
            entries_[slot].key = key;
            entries_[slot].last_step = step;
            push_front(slot);
            map_.emplace(key, slot);
            return slot;
        }
        // Full: only evict LRU tail if it was untouched in both `step` and `step - 1`.
        if (tail_ == kInvalid || step < 2U || entries_[tail_].last_step >= step - 1U) {
            ++stats_.bypasses;
            return kInvalid;
        }
        slot = tail_;
        map_.erase(entries_[slot].key);
        ++stats_.evictions;
        entries_[slot].key = key;
        entries_[slot].last_step = step;
        move_to_front(slot);
        map_.emplace(key, slot);
        return slot;
    }

private:
    struct Entry {
        std::uint64_t key = 0;
        std::uint32_t last_step = 0;
        std::uint32_t prev = kInvalid;
        std::uint32_t next = kInvalid;
    };

    void push_front(std::uint32_t slot) noexcept {
        entries_[slot].prev = kInvalid;
        entries_[slot].next = head_;
        if (head_ != kInvalid) {
            entries_[head_].prev = slot;
        } else {
            tail_ = slot;
        }
        head_ = slot;
    }

    void unlink(std::uint32_t slot) noexcept {
        const std::uint32_t p = entries_[slot].prev;
        const std::uint32_t n = entries_[slot].next;
        if (p != kInvalid) {
            entries_[p].next = n;
        } else {
            head_ = n;
        }
        if (n != kInvalid) {
            entries_[n].prev = p;
        } else {
            tail_ = p;
        }
        entries_[slot].prev = kInvalid;
        entries_[slot].next = kInvalid;
    }

    void move_to_front(std::uint32_t slot) noexcept {
        if (slot == head_) return;
        unlink(slot);
        push_front(slot);
    }

    std::size_t capacity_ = 0;
    std::vector<Entry> entries_;
    std::unordered_map<std::uint64_t, std::uint32_t> map_;
    std::uint32_t head_ = kInvalid;
    std::uint32_t tail_ = kInvalid;
    std::size_t next_free_ = 0;
    StepStats stats_{};
};

} // namespace strix::magi2
