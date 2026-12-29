#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SCREEN_HD __host__ __device__
#else
#define STRIX_SCREEN_HD
#endif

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
[[nodiscard]] STRIX_SCREEN_HD constexpr ArgmaxPick merge_argmax(ArgmaxPick a, ArgmaxPick b) noexcept {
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

namespace screen_detail {
inline constexpr float max_float = std::numeric_limits<float>::max();
inline constexpr float eps = std::numeric_limits<float>::epsilon();
inline constexpr float inf = std::numeric_limits<float>::infinity();

STRIX_SCREEN_HD inline bool finite(float v) {
    return v >= -max_float && v <= max_float;
}

STRIX_SCREEN_HD inline double tie_margin(double v) {
    const double mag = v < 0 ? -v : v;
    return 4.0 * eps * (mag > 1 ? mag : 1);
}

// Nonempty range with validated token offset.
template<class Exact>
[[nodiscard]] STRIX_SCREEN_HD ScreenedArgmax reduce(
    const LogitBounds* bounds, std::size_t rows, std::uint32_t offset,
    std::size_t capacity, Exact& exact) {
    auto row = [&](std::size_t i) -> ArgmaxPick {
        const float v = exact(i);
        if (!finite(v)) return {0, 0, 3};
        return {offset + static_cast<std::uint32_t>(i), v, 0};
    };
    auto full = [&](ScreenFallback why) {
        ArgmaxPick best;
        for (std::size_t i = 0; i < rows; ++i)
            best = merge_argmax(best, row(i));
        return ScreenedArgmax{best, why};
    };

    float floor = bounds[0].lower;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto& b = bounds[r];
        if (!finite(b.lower) || !finite(b.upper) || b.lower > b.upper)
            return full(ScreenFallback::invalid_bounds);
        if (b.lower > floor) floor = b.lower;
    }

    // Strict exclusion preserves all ties. Count first so overflow never
    // evaluates a truncated candidate list.
    std::size_t count = 0;
    const double margin = tie_margin(floor);
    std::size_t close = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto& b = bounds[r];
        if (b.upper >= floor && ++count > capacity)
            return full(ScreenFallback::overflow);
        if (b.upper >= floor - margin && b.upper <= floor + margin) ++close;
    }
    if (close > 1) return full(ScreenFallback::near_tie);

    ArgmaxPick best;
    float second = -inf;
    for (std::size_t i = 0; i < rows; ++i) {
        if (bounds[i].upper < floor) continue;
        const auto candidate = row(i);
        if (candidate.status || candidate.value < bounds[i].lower ||
            candidate.value > bounds[i].upper)
            return full(ScreenFallback::invalid_bounds);
        if (!(best.status & 2U)) {
            const float loser = best.value < candidate.value ? best.value : candidate.value;
            if (loser > second) second = loser;
        }
        best = merge_argmax(best, candidate);
    }
    if (static_cast<double>(best.value) - second <= tie_margin(best.value))
        return full(ScreenFallback::near_tie);
    return {best, ScreenFallback::none};
}

} // namespace screen_detail

// exact(local_index) must be repeatable. Fallback rescans the entire local
// vocabulary. Only the resulting pick needs to travel between ranks.
template<class Exact>
[[nodiscard]] ScreenedArgmax screened_argmax_reduce(
    std::span<const LogitBounds> bounds, std::uint32_t offset,
    std::size_t capacity, Exact exact) {
    if (bounds.empty()) return {};
    if (bounds.size() - 1 > std::numeric_limits<std::uint32_t>::max() - offset)
        throw std::overflow_error("LM head vocabulary exceeds token range");

    return screen_detail::reduce(bounds.data(), bounds.size(), offset, capacity, exact);
}

} // namespace strix::core

#undef STRIX_SCREEN_HD
