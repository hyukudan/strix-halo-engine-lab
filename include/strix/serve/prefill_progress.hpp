#pragma once
// Lock-free live prefill progress tracking for /metrics and /slots.
//
// Inspired by Halogen 0.23.1 / 0.23.12: prompt processing counters update while
// prefill chunks execute (not only when a request completes), so dashboards and
// slot scrapers observe live progress without blocking or taking a mutex.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strix::serve {

struct PrefillProgressSnapshot {
    std::uint64_t processed_tokens = 0;
    std::uint64_t cached_tokens = 0;
    std::uint64_t total_tokens = 0;
    bool is_prefilling = false;

    bool operator==(const PrefillProgressSnapshot&) const = default;

    [[nodiscard]] double fraction() const noexcept {
        if (total_tokens == 0) return is_prefilling ? 0.0 : 1.0;
        const std::uint64_t covered = cached_tokens + processed_tokens;
        if (covered >= total_tokens) return 1.0;
        return static_cast<double>(covered) / static_cast<double>(total_tokens);
    }
};

class PrefillProgress {
public:
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
                  "PrefillProgress requires lock-free 64-bit atomics");
    static_assert(std::atomic<bool>::is_always_lock_free,
                  "PrefillProgress requires lock-free bool atomics");

    std::atomic<std::uint64_t> processed_tokens{0};
    std::atomic<std::uint64_t> cached_tokens{0};
    std::atomic<std::uint64_t> total_tokens{0};
    std::atomic<bool> is_prefilling{false};

    PrefillProgress() noexcept = default;
    PrefillProgress(const PrefillProgress&) = delete;
    PrefillProgress& operator=(const PrefillProgress&) = delete;
    PrefillProgress(PrefillProgress&&) = delete;
    PrefillProgress& operator=(PrefillProgress&&) = delete;

    void begin(std::uint64_t total, std::uint64_t cached = 0) noexcept {
        total_tokens.store(total, std::memory_order_relaxed);
        cached_tokens.store(cached, std::memory_order_relaxed);
        processed_tokens.store(0, std::memory_order_relaxed);
        is_prefilling.store(true, std::memory_order_release);
    }

    void advance(std::uint64_t chunk_tokens) noexcept {
        processed_tokens.fetch_add(chunk_tokens, std::memory_order_relaxed);
    }

    void set_processed(std::uint64_t processed) noexcept {
        processed_tokens.store(processed, std::memory_order_relaxed);
    }

    void finish() noexcept {
        is_prefilling.store(false, std::memory_order_release);
    }

    void reset() noexcept {
        is_prefilling.store(false, std::memory_order_release);
        processed_tokens.store(0, std::memory_order_relaxed);
        cached_tokens.store(0, std::memory_order_relaxed);
        total_tokens.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] PrefillProgressSnapshot snapshot() const noexcept {
        PrefillProgressSnapshot snap;
        snap.is_prefilling = is_prefilling.load(std::memory_order_acquire);
        snap.processed_tokens = processed_tokens.load(std::memory_order_relaxed);
        snap.cached_tokens = cached_tokens.load(std::memory_order_relaxed);
        snap.total_tokens = total_tokens.load(std::memory_order_relaxed);
        return snap;
    }
};

// Fixed-size slot array of lock-free PrefillProgress trackers.
class PrefillProgressTable {
public:
    explicit PrefillProgressTable(std::size_t slot_count)
        : slots_(std::vector<std::unique_ptr<PrefillProgress>>()) {
        slots_.reserve(slot_count);
        for (std::size_t i = 0; i < slot_count; ++i)
            slots_.push_back(std::make_unique<PrefillProgress>());
    }

    [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }

    [[nodiscard]] PrefillProgress& slot(std::size_t index) {
        if (index >= slots_.size()) throw std::out_of_range("PrefillProgressTable slot index out of range");
        return *slots_[index];
    }

    [[nodiscard]] const PrefillProgress& slot(std::size_t index) const {
        if (index >= slots_.size()) throw std::out_of_range("PrefillProgressTable slot index out of range");
        return *slots_[index];
    }

    [[nodiscard]] std::size_t active_prefill_slots() const noexcept {
        std::size_t active = 0;
        for (const auto& entry : slots_) {
            if (entry->is_prefilling.load(std::memory_order_acquire)) ++active;
        }
        return active;
    }

    [[nodiscard]] PrefillProgressSnapshot aggregate() const noexcept {
        PrefillProgressSnapshot total;
        for (const auto& entry : slots_) {
            const auto snap = entry->snapshot();
            if (!snap.is_prefilling) continue;
            total.is_prefilling = true;
            total.processed_tokens += snap.processed_tokens;
            total.cached_tokens += snap.cached_tokens;
            total.total_tokens += snap.total_tokens;
        }
        return total;
    }

private:
    std::vector<std::unique_ptr<PrefillProgress>> slots_;
};

} // namespace strix::serve
