#pragma once

#include <cstdint>

namespace strix::moe {

template <std::uint32_t MaxExperts>
struct DhondtSplitK {
    static_assert(MaxExperts > 0);
    std::uint32_t splits[MaxExperts]{};
    std::uint32_t active{};
    bool valid{};
};

// Mandatory first split per positive weight, then highest w/(k+1).
// This balances prospective loads, without guaranteeing a minimax partition.
// Splits are uncapped even when the budget exceeds the total work.
// Invalid inputs return zero splits. Empty work admits only a zero budget.
template <std::uint32_t MaxExperts>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr DhondtSplitK<MaxExperts> plan_dhondt_splitk(
    const std::uint32_t* work, std::uint32_t count, std::uint32_t budget) noexcept {
    DhondtSplitK<MaxExperts> plan{};
    if (count > MaxExperts || (count && !work)) return plan;

    std::uint64_t total = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        total += work[i];
        if (work[i]) ++plan.active;
    }
    if (!total) {
        plan.valid = budget == 0;
        return plan;
    }
    if (budget < plan.active) return plan;

    // For R extra seats, at most R quotients w/d (d >= 2) reach
    // total/R, since sum floor(w*R/total) <= R. Award all such seats
    // together. Fewer than 2*active seats then need individual scans.
    const auto extra = budget - plan.active;
    auto remaining = budget;
    for (std::uint32_t i = 0; i < count; ++i) {
        if (!work[i]) continue;
        const auto quota = static_cast<std::uint32_t>(std::uint64_t{work[i]} * extra / total);
        plan.splits[i] = quota ? quota : 1U;
        remaining -= plan.splits[i];
    }
    while (remaining) {
        std::uint32_t best = 0;
        for (std::uint32_t i = 1; i < count; ++i) {
            // Strict comparison keeps the lowest index on exact ties.
            if (std::uint64_t{work[i]} * (plan.splits[best] + 1U) >
                std::uint64_t{work[best]} * (plan.splits[i] + 1U)) best = i;
        }
        ++plan.splits[best];
        --remaining;
    }
    plan.valid = true;
    return plan;
}

// One word per token for the same 64 K-blocks. Pass the live prefix
// of an 8- or 16-token bucket. A zero-length prefix needs no storage.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::uint64_t union_nonzero_mask(const std::uint64_t* masks, std::uint32_t tokens) noexcept {
    std::uint64_t result = 0;
    for (std::uint32_t i = 0; i < tokens; ++i) result |= masks[i];
    return result;
}

}  // namespace strix::moe
