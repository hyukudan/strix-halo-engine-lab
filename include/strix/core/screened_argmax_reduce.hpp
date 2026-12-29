#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::core {

// Inclusive bounds on the final logit. A finite interval certifies finiteness.
// Supply an unbounded interval for any row without that guarantee.
struct LogitBounds { float lower, upper; };

enum class ScreenFallback { none, invalid_bounds, overflow, near_tie };

struct ArgmaxPick {
    std::uint32_t token = 0;
    float value = 0;
    // Shared greedy status: bit 0 saw non-finite, bit 1 no finite winner.
    std::uint32_t status = 2;
};

// Also combines disjoint vocabulary ranks in arbitrary reduction order.
[[nodiscard]] constexpr ArgmaxPick merge_argmax(ArgmaxPick a, ArgmaxPick b) noexcept {
    const auto flags = (a.status | b.status) & 1U;
    if (!(b.status & 2U) && ((a.status & 2U) || b.value > a.value ||
                             (b.value == a.value && b.token < a.token)))
        a = b;
    a.status |= flags;
    return a;
}

struct ScreenedArgmax {
    ArgmaxPick pick{};
    ScreenFallback fallback = ScreenFallback::none;
};

// exact(local_index) must be repeatable. Fallback rescans the entire local
// vocabulary. Only the resulting pick needs to travel between ranks.
template<class Exact>
[[nodiscard]] ScreenedArgmax screened_argmax_reduce(
    std::span<const LogitBounds> bounds, std::uint32_t offset,
    std::size_t capacity, Exact exact) {
    if (bounds.empty()) return {};
    if (bounds.size() - 1 > std::numeric_limits<std::uint32_t>::max() - offset)
        throw std::overflow_error("LM head vocabulary exceeds token range");

    auto row = [&](std::size_t i) -> ArgmaxPick {
        const float v = exact(i);
        if (!std::isfinite(v)) return {0, 0, 3};
        return {offset + static_cast<std::uint32_t>(i), v, 0};
    };
    auto full = [&](ScreenFallback why) {
        ArgmaxPick best;
        for (std::size_t i = 0; i < bounds.size(); ++i)
            best = merge_argmax(best, row(i));
        return ScreenedArgmax{best, why};
    };

    float floor = bounds.front().lower;
    for (const auto& b : bounds) {
        if (!std::isfinite(b.lower) || !std::isfinite(b.upper) || b.lower > b.upper)
            return full(ScreenFallback::invalid_bounds);
        floor = std::max(floor, b.lower);
    }

    // Strict exclusion preserves all ties. Count first so overflow never
    // evaluates a truncated candidate list.
    std::size_t count = 0;
    const double margin = 4.0 * std::numeric_limits<float>::epsilon() *
                          std::max(1.0, std::abs(static_cast<double>(floor)));
    std::size_t close = 0;
    for (const auto& b : bounds) {
        if (b.upper >= floor && ++count > capacity)
            return full(ScreenFallback::overflow);
        if (b.upper >= floor - margin && b.upper <= floor + margin) ++close;
    }
    if (close > 1) return full(ScreenFallback::near_tie);

    ArgmaxPick best;
    float second = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < bounds.size(); ++i) {
        if (bounds[i].upper < floor) continue;
        const auto candidate = row(i);
        if (candidate.status || candidate.value < bounds[i].lower ||
            candidate.value > bounds[i].upper)
            return full(ScreenFallback::invalid_bounds);
        if (!(best.status & 2U))
            second = std::max(second, std::min(best.value, candidate.value));
        best = merge_argmax(best, candidate);
    }
    if (static_cast<double>(best.value) - second <=
        4.0 * std::numeric_limits<float>::epsilon() * std::max(1.0F, std::abs(best.value)))
        return full(ScreenFallback::near_tie);
    return {best, ScreenFallback::none};
}

} // namespace strix::core
