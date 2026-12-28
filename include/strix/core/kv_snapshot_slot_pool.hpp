#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_KV_SLOT_HD __host__ __device__
#else
#define STRIX_KV_SLOT_HD
#endif

namespace strix::core {

// Metadata for caller-owned snapshot storage. EntryId and zero sentinel match PrefixCache.
// Serialize access, including lookup + pin. Hold one pin per active request until its
// last device read completes. If cache removal meets a pin, retry release after unpin.
template <std::size_t Capacity>
class KvSnapshotSlotPool {
    static_assert(Capacity > 0);

  public:
    using EntryId = std::uint64_t;
    using Slot = std::size_t;
    static constexpr EntryId kInvalidEntryId = 0;
    static constexpr Slot kInvalidSlot = Capacity;

    STRIX_KV_SLOT_HD explicit constexpr KvSnapshotSlotPool(std::uint64_t byte_budget) noexcept
        : budget_(byte_budget) {}

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] STRIX_KV_SLOT_HD constexpr std::uint64_t bytes_used() const noexcept { return used_; }
    [[nodiscard]] STRIX_KV_SLOT_HD constexpr std::uint64_t byte_budget() const noexcept { return budget_; }

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr EntryId entry_id(Slot slot) const noexcept {
        return slot < Capacity ? slots_[slot].id : kInvalidEntryId;
    }

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr Slot lookup(EntryId id) const noexcept {
        for (Slot i = 0; i < size_; ++i) {
            if (slots_[order_[i]].id == id) return order_[i];
        }
        return kInvalidSlot;
    }

    // Reserve an unpinned slot. No implicit eviction, resizing or duplicate insertion.
    [[nodiscard]] STRIX_KV_SLOT_HD constexpr Slot acquire(EntryId id, std::uint64_t bytes) noexcept {
        if (!id || !bytes || bytes > budget_ - used_ || size_ == Capacity ||
            lookup(id) != kInvalidSlot) return kInvalidSlot;
        for (Slot i = 0; i < Capacity; ++i) {
            if (slots_[i].id) continue;
            slots_[i] = {id, bytes, 0};
            order_[size_++] = i;
            used_ += bytes;
            return i;
        }
        return kInvalidSlot;
    }

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr bool pin(EntryId id) noexcept {
        const Slot slot = lookup(id);
        if (slot == kInvalidSlot || slots_[slot].pins == UINT64_MAX) return false;
        ++slots_[slot].pins;
        return true;
    }

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr bool unpin(EntryId id) noexcept {
        const Slot slot = lookup(id);
        if (slot == kInvalidSlot || !slots_[slot].pins) return false;
        --slots_[slot].pins;
        return true;
    }

    [[nodiscard]] STRIX_KV_SLOT_HD constexpr bool release(EntryId id) noexcept {
        for (Slot i = 0; i < size_; ++i) {
            const auto& record = slots_[order_[i]];
            if (record.id != id) continue;
            if (record.pins) return false;
            erase(i);
            return true;
        }
        return false;
    }

    // FIFO by acquisition time. Lookup and pinning preserve age and physical indices.
    [[nodiscard]] STRIX_KV_SLOT_HD constexpr EntryId evict_oldest() noexcept {
        for (Slot i = 0; i < size_; ++i) {
            if (!slots_[order_[i]].pins) return erase(i);
        }
        return kInvalidEntryId;
    }

  private:
    struct Record {
        EntryId id;
        std::uint64_t bytes;
        std::uint64_t pins;
    };

    STRIX_KV_SLOT_HD constexpr EntryId erase(Slot position) noexcept {
        auto& record = slots_[order_[position]];
        const EntryId id = record.id;
        used_ -= record.bytes;
        record = {};
        --size_;
        for (Slot i = position; i < size_; ++i) order_[i] = order_[i + 1];
        return id;
    }

    Record slots_[Capacity]{};
    Slot order_[Capacity]{};
    std::size_t size_ = 0;
    std::uint64_t used_ = 0;
    const std::uint64_t budget_;
};

} // namespace strix::core

#undef STRIX_KV_SLOT_HD
