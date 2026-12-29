#pragma once

#include "strix/core/continuous_slot_refill.hpp"
#include "strix/core/kv_epoch_guard.hpp"
#include "strix/core/kv_snapshot_slot_pool.hpp"

#include <exception>

namespace strix::core {

// Single owner, metadata only. Handles are local to this object's lifetime.
// Serialize calls and fence device reads/writes before advance or reclamation.
// The caller owns storage and matches prefix tokens to the cache entry ID.
template <std::size_t MaxSlots, std::size_t MaxWaiting, std::size_t MaxSnapshots>
class ServingSlotLifecycle {
    using Scheduler = ContinuousSlotRefill<MaxSlots, MaxWaiting>;
    using Pool = KvSnapshotSlotPool<MaxSnapshots>;

  public:
    using Request = typename Scheduler::Request;
    using Lane = typename Scheduler::Lane;
    using Step = typename Scheduler::Step;
    using EntryId = typename Pool::EntryId;

    struct Snapshot {
        EntryId id{};
        std::size_t slot{Pool::kInvalidSlot};
        std::uint64_t generation{};
        explicit constexpr operator bool() const noexcept { return generation != 0; }
    };

    constexpr ServingSlotLifecycle(KvEpochGuard guard, std::uint64_t byte_budget) noexcept
        : guard_(guard), pool_(byte_budget) {}
    ServingSlotLifecycle(const ServingSlotLifecycle&) = delete;
    ServingSlotLifecycle& operator=(const ServingSlotLifecycle&) = delete;

    [[nodiscard]] constexpr auto active_count() const noexcept { return scheduler_.active_count(); }
    [[nodiscard]] constexpr auto waiting_count() const noexcept { return scheduler_.waiting_count(); }
    [[nodiscard]] constexpr auto snapshot_count() const noexcept { return pool_.size(); }
    [[nodiscard]] constexpr auto bytes_used() const noexcept { return pool_.bytes_used(); }
    [[nodiscard]] constexpr auto stamp() const noexcept { return guard_.stamp(); }
    [[nodiscard]] constexpr Lane lane(std::size_t index) const noexcept { return scheduler_.lane(index); }

    [[nodiscard]] constexpr bool drained() const noexcept {
        return !active_count() && !waiting_count() && !snapshot_count() && !bytes_used();
    }

    [[nodiscard]] constexpr bool submit(Request request) noexcept {
        const auto live = stamp();
        return guard_.lookup(&live, 1) == KvEpochGuard::Result::hit && scheduler_.submit(request);
    }

    // Reserve before capture. Only publish after the snapshot is fully written.
    // Release also rolls back an unfinished capture.
    [[nodiscard]] constexpr Snapshot acquire(EntryId id, std::uint64_t bytes,
                                             std::uint64_t prefix_tokens) noexcept {
        const auto live = stamp();
        if (generation_ == UINT64_MAX ||
            guard_.lookup(&live, prefix_tokens) != KvEpochGuard::Result::hit) return {};
        const auto slot = pool_.acquire(id, bytes);
        if (slot == Pool::kInvalidSlot) return {};
        pages_[slot] = {live, prefix_tokens, ++generation_, false};
        return {id, slot, generation_};
    }

    [[nodiscard]] constexpr bool publish(Snapshot snapshot) noexcept {
        if (!owns(snapshot) || pages_[snapshot.slot].published) return false;
        pages_[snapshot.slot].published = true;
        return true;
    }

    [[nodiscard]] constexpr bool release(Snapshot snapshot) noexcept {
        if (!owns(snapshot) || !pool_.release(snapshot.id)) return false;
        pages_[snapshot.slot] = {};
        return true;
    }

    // One restore per request, before decoding. A pin lasts through the final step.
    [[nodiscard]] constexpr bool restore(Lane request, Snapshot snapshot,
                                         std::uint64_t matched_tokens) noexcept {
        if (!owns(snapshot) || request.slot >= MaxSlots || pins_[request.slot]) return false;
        const auto& page = pages_[snapshot.slot];
        if (!page.published || matched_tokens != page.tokens ||
            guard_.lookup(&page.stamp, matched_tokens) != KvEpochGuard::Result::hit) return false;
        for (std::size_t i = 0; i < active_count(); ++i) {
            const auto current = lane(i);
            if (current.slot != request.slot) continue;
            if (current.epoch != request.epoch || current.request.id != request.request.id ||
                current.generated || request.generated || !pool_.pin(snapshot.id)) return false;
            pins_[current.slot] = snapshot.id;
            return true;
        }
        return false;
    }

    [[nodiscard]] constexpr bool advance(const Step* steps, std::size_t count) noexcept {
        // Scheduler validates atomically. Compare physical epochs after compaction.
        if (!scheduler_.advance(steps, count)) return false;
        std::uint64_t epochs[MaxSlots]{};
        for (std::size_t i = 0; i < active_count(); ++i) {
            const auto current = lane(i);
            epochs[current.slot] = current.epoch;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto& step = steps[i];
            auto& pin = pins_[step.slot];
            if (pin && epochs[step.slot] != step.epoch) {
                if (!pool_.unpin(pin)) std::terminate(); // Internal ownership violation.
                pin = 0;
            }
        }
        return true;
    }

    // Reload or incompatible configuration requires quiescence. Discard all
    // cached handles on invalidation. Pure capacity growth preserves them.
    [[nodiscard]] constexpr bool configure(KvEpochGuard::Identity identity, std::uint64_t cap,
                                           bool reload = false) noexcept {
        auto next = guard_;
        next.configure(identity, cap);
        if (reload && next.stamp().epoch == stamp().epoch) next.bump_epoch();
        if (next.stamp().epoch != stamp().epoch) {
            if (active_count() || waiting_count()) return false;
            for (const auto& page : pages_)
                if (page.generation && !page.published) return false;
            while (pool_.size())
                if (!pool_.evict_oldest()) std::terminate();
            for (auto& page : pages_) page = {};
        }
        guard_ = next;
        return true;
    }

  private:
    struct Page {
        KvEpochGuard::Stamp stamp;
        std::uint64_t tokens;
        std::uint64_t generation;
        bool published;
    };

    [[nodiscard]] constexpr bool owns(Snapshot snapshot) const noexcept {
        return snapshot && snapshot.slot < MaxSnapshots && pool_.entry_id(snapshot.slot) == snapshot.id &&
               pages_[snapshot.slot].generation == snapshot.generation;
    }

    Scheduler scheduler_{};
    KvEpochGuard guard_;
    Pool pool_;
    Page pages_[MaxSnapshots]{};
    EntryId pins_[MaxSlots]{};
    std::uint64_t generation_{};
};

} // namespace strix::core
