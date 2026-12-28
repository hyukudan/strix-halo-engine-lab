#pragma once
#include <algorithm>
#include <span>

namespace strix::exec {

// Shared geometry of the prompt router sample and its landing trigger.
inline constexpr unsigned prompt_probe_rows = 512U;

// Saturating subtraction also handles a stale estimate after a capacity change.
constexpr unsigned available_prefetch(unsigned capacity, unsigned reserved, unsigned limit) {
    return std::min(limit, capacity - std::min(capacity, reserved));
}

constexpr unsigned native_prompt_bank(unsigned spares) {
    return std::max(1U, spares / 2U);
}

// Dense sweeps can borrow the idle end of the consumer bank. Preserve
// the measured reserve fraction on the smaller decode-retaining pool.
constexpr unsigned prompt_consumer_reserve(unsigned capacity) {
    return capacity == 256U || capacity == 80U ? capacity * 5U / 16U : 0U;
}

struct PrefillLookahead {
    unsigned capacity, consumer_misses;
    constexpr unsigned budget(unsigned target, unsigned reserve) const {
        return available_prefetch(capacity, std::max(reserve, consumer_misses), target);
    }
    constexpr unsigned partition() const {
        return budget(native_prompt_bank(capacity), 0);
    }
    // A dense long prompt can borrow the idle half of a short consumer.
    constexpr unsigned prefix(unsigned rows, bool dense, unsigned long_rows,
                              unsigned reserve, unsigned rows_per_miss) const {
        if (dense && rows >= long_rows && reserve) return budget(capacity, reserve);
        if (!dense || !rows_per_miss) return partition();
        return std::min(partition(), 1U + rows / rows_per_miss);
    }
    // A capacity refusal can mean a hit itself occupied a transient slot.
    constexpr unsigned retry(unsigned initial) const {
        return std::min(initial / 2U, capacity / 2U);
    }
};

// A hit needs a map entry but no new slot. Stop before the first
// miss that would borrow from the consumer's bank.
template<class Resident>
constexpr unsigned native_prompt_width(const auto& ids, unsigned bank, Resident resident) {
    unsigned width = 0;
    for (auto id : ids) {
        if (!resident(id)) {
            if (!bank) break;
            --bank;
        }
        ++width;
    }
    return width;
}

// The backend returns false only for an atomic capacity refusal. Preserve
// the measured half-bank fallback before retrying a narrower prefix.
template<class Resident, class Acquire>
unsigned admit_prompt_prefix(std::span<const unsigned> ids, PrefillLookahead policy,
                             unsigned budget, Resident resident, Acquire acquire) {
    const auto attempt = [&](unsigned misses) {
        const auto width = native_prompt_width(ids, misses, resident);
        return width && acquire(width) ? width : 0U;
    };
    if (const auto width = attempt(budget)) return width;
    const auto bank = native_prompt_bank(policy.capacity);
    if (budget > bank) {
        if (const auto width = attempt(bank)) return width;
    }
    const auto retry = policy.retry(budget);
    return retry ? attempt(retry) : 0U;
}

} // namespace strix::exec
