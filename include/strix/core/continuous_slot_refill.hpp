#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_REFILL_HD __host__ __device__
#else
#define STRIX_REFILL_HD
#endif

namespace strix::core {

// Single owner. Dense lane indices may change after any mutation. Physical slots
// stay fixed for surviving requests. Key external token/KV state by (slot, epoch):
// fence old writes before reuse and initialize fresh state before the first read.
// This scheduler holds metadata only. Epochs are local to one scheduler lifetime.
template <std::size_t MaxSlots, std::size_t MaxWaiting>
class ContinuousSlotRefill {
    static_assert(MaxSlots > 0 && MaxWaiting > 0);

  public:
    struct Request {
        std::uint64_t id;
        std::uint32_t max_tokens;
    };
    struct Lane {
        std::size_t slot;
        std::uint64_t epoch;
        Request request;
        std::uint32_t generated;
    };
    struct Step {
        std::size_t slot;
        std::uint64_t epoch;
        std::uint32_t generated; // Position before this token.
        bool eos;
    };

    STRIX_REFILL_HD constexpr ContinuousSlotRefill() noexcept = default;

    [[nodiscard]] STRIX_REFILL_HD constexpr std::size_t active_count() const noexcept { return active_; }
    [[nodiscard]] STRIX_REFILL_HD constexpr std::size_t waiting_count() const noexcept { return waiting_; }

    // Snapshot in ascending physical slot order. Invalid index returns an empty lane.
    [[nodiscard]] STRIX_REFILL_HD constexpr Lane lane(std::size_t index) const noexcept {
        return index < active_ ? slots_[order_[index]] : Lane{MaxSlots, 0, {}, 0};
    }

    // IDs must be nonzero and unique among live and waiting requests.
    [[nodiscard]] STRIX_REFILL_HD constexpr bool submit(Request request) noexcept {
        if (!request.id || !request.max_tokens || waiting_ == MaxWaiting) return false;
        std::size_t free_slot = MaxSlots;
        for (std::size_t i = 0; i < MaxSlots; ++i) {
            if (slots_[i].request.id == request.id) return false;
            if (!slots_[i].request.id && free_slot == MaxSlots && slots_[i].epoch != UINT64_MAX)
                free_slot = i;
        }
        for (std::size_t i = 0; i < waiting_; ++i)
            if (queue_[(head_ + i) % MaxWaiting].id == request.id) return false;

        if (free_slot != MaxSlots) {
            bind(free_slot, request);
            compact();
        } else {
            // Reserve enough future epochs for every accepted FIFO entry.
            std::size_t needed = waiting_ + 1;
            for (const Lane& current : slots_) {
                const auto remaining = UINT64_MAX - current.epoch;
                if (remaining >= needed) {
                    needed = 0;
                    break;
                }
                needed -= static_cast<std::size_t>(remaining);
            }
            if (needed) return false;
            queue_[(head_ + waiting_) % MaxWaiting] = request;
            ++waiting_;
        }
        return true;
    }

    // Commit one token per listed lane, including EOS. Validate the entire batch
    // before mutation. Simultaneous finishes take FIFO entries in slot order,
    // independent of input order. Replacements never consume a step in this batch.
    [[nodiscard]] STRIX_REFILL_HD constexpr bool advance(const Step* steps, std::size_t count) noexcept {
        if (!steps || !count || count > active_) return false;
        enum Action : unsigned char { skip, keep, finish };
        Action actions[MaxSlots]{};
        for (std::size_t i = 0; i < count; ++i) {
            const Step step = steps[i];
            if (step.slot >= MaxSlots || actions[step.slot] != skip) return false;
            const Lane& current = slots_[step.slot];
            if (!current.request.id || current.epoch != step.epoch || current.generated != step.generated)
                return false;
            const bool done = step.eos || current.generated + 1 == current.request.max_tokens;
            actions[step.slot] = done ? finish : keep;
        }
        for (std::size_t i = 0; i < MaxSlots; ++i) {
            if (actions[i] == keep) {
                ++slots_[i].generated;
            } else if (actions[i] == finish) {
                slots_[i] = {i, slots_[i].epoch, {}, 0};
            }
        }
        // Never wrap an epoch. An exhausted slot is permanently retired.
        for (std::size_t i = 0; i < MaxSlots && waiting_; ++i) {
            if (slots_[i].request.id || slots_[i].epoch == UINT64_MAX) continue;
            bind(i, queue_[head_]);
            queue_[head_] = {};
            head_ = (head_ + 1) % MaxWaiting;
            --waiting_;
        }
        compact();
        return true;
    }

  private:
    STRIX_REFILL_HD constexpr void bind(std::size_t slot, Request request) noexcept {
        slots_[slot] = {slot, slots_[slot].epoch + 1, request, 0};
    }

    STRIX_REFILL_HD constexpr void compact() noexcept {
        active_ = 0;
        for (std::size_t i = 0; i < MaxSlots; ++i)
            if (slots_[i].request.id) order_[active_++] = i;
    }

    Lane slots_[MaxSlots]{};
    std::size_t order_[MaxSlots]{};
    Request queue_[MaxWaiting]{};
    std::size_t active_{};
    std::size_t waiting_{};
    std::size_t head_{};
};

} // namespace strix::core

#undef STRIX_REFILL_HD
