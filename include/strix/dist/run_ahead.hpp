#pragma once

#include "strix/env_flags.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strix::dist {

// One reading of STRIX_HIP_RUN_AHEAD, three states: unset, "0", "1". The pair transport run-ahead below is opt-in
// (only a leading '1' enables it); the local resident HIP decode advance (serve/async_decode.hpp) is opt-out (only a
// leading '0' disables it). Both read this value, so the switch has one owner and no second default.
inline const char* hip_run_ahead_setting() {
    return envcfg::text("STRIX_HIP_RUN_AHEAD");
}

inline bool hip_run_ahead_enabled() {
    return envcfg::parse_flag(hip_run_ahead_setting(), false);
}

// Capacity is chosen at setup from the largest admitted step. The progress
// worker owns retired; the launch owner can check space before it publishes a
// producer. Exhaustion is a contract error rather than a mid-step wait.
constexpr bool run_ahead_slot_available(std::uint64_t posted, std::uint64_t retired, std::size_t capacity) noexcept {
    return posted - retired < capacity;
}

// An idle progress worker parks on an epoch. Publication and shutdown both
// advance it, so a wake between the predicate and wait cannot be lost.
class RunAheadWake {
public:
    [[nodiscard]] std::uint64_t snapshot() const noexcept { return epoch_.load(std::memory_order_acquire); }

    // Instantiate wait and notify in the host transport library so HIP
    // translation units use the configured C++ toolchain's atomic-wait ABI.
    void wait(std::uint64_t epoch) const noexcept;
    void signal() noexcept;

private:
    std::atomic<std::uint64_t> epoch_{0};
};

}  // namespace strix::dist
