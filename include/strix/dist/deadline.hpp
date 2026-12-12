#pragma once
#include <chrono>

namespace strix::dist {

// Millisecond budgets are added to steady_clock::now() after conversion
// to the native tick. Reserve the other half of the range for uptime.
inline constexpr auto max_wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::steady_clock::duration::max() / 2);

// Stop wins over a ready flag after terminal failure. Checking the clock in
// batches keeps it off the successful hot path after the first poll.
template<class Ready, class Stop, class Pause>
bool wait_until(std::chrono::steady_clock::time_point deadline, Ready ready, Stop stop, Pause pause) {
    for (unsigned poll = 0;; ++poll) {
        if (stop()) return false;
        if (ready()) return true;
        if ((poll & 1023U) == 0 && std::chrono::steady_clock::now() >= deadline) return false;
        pause();
    }
}

}  // namespace strix::dist
