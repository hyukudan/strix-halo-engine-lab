#pragma once

#include <algorithm>
#include <limits>
#include <cstdint>

namespace strix::spec {

// One completed target pass. A zero lookup count denotes unavailable telemetry.
struct MissSample {
    std::uint64_t files = 0, lookups = 0;
    double miss_ms = 0.0;

    [[nodiscard]] constexpr double cost_ms() const noexcept {
        return miss_ms > 0 && miss_ms <= std::numeric_limits<double>::max() ? static_cast<double>(files) * miss_ms : 0.0;
    }
};

// Request-local ceiling, in target rows including the anchor. Start with
// demand alone so a cold scan cannot fill the cache with unverified suffixes.
class MissBudgetController {
public:
    [[nodiscard]] constexpr unsigned limit(unsigned room) const noexcept {
        return std::min(room, rows_);
    }

    // Maximum speculative draft tokens (excluding the anchor row) given max_drafts room.
    [[nodiscard]] constexpr unsigned draft_limit(unsigned max_drafts) const noexcept {
        const unsigned total_room = max_drafts == std::numeric_limits<unsigned>::max()
            ? max_drafts : max_drafts + 1U;
        const unsigned capped = limit(total_room);
        return capped > 1U ? capped - 1U : 0U;
    }

    constexpr void observe(MissSample sample, unsigned rows, unsigned accepted, double plain_ms) noexcept {
        if (!sample.lookups || !rows || accepted >= rows) return;
        const double misses = static_cast<double>(sample.files);
        const bool hot = misses <= 0.01 * static_cast<double>(sample.lookups);
        if (rows == 1) baseline_ = misses;
        const double extra = std::max(0.0, misses - baseline_ * (1.0 + accepted));
        const double cost = sample.files ? sample.cost_ms() * (extra / misses) : 0.0;
        const bool over = rows > 1 && cost > accepted * std::max(0.0, plain_ms);
        if (!hot || over || (rows > 1 && !accepted && ++dry_ >= 2)) {
            rows_ = rows > 1 ? std::min(rows_, rows - 1) : 1;
            warm_ = dry_ = 0;
            return;
        }
        if (rows < rows_ || (rows > 1 && !accepted)) {
            warm_ = 0;
            return;
        }
        dry_ = 0;
        if (++warm_ >= (rows == 1 ? 4U : 8U)) {
            ++rows_;
            warm_ = 0;
        }
    }

private:
    unsigned rows_ = 1, warm_ = 0, dry_ = 0;
    double baseline_ = 0;
};

}  // namespace strix::spec
