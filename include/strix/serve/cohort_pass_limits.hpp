#pragma once

#include "strix/exec/cohort_limits.hpp"

#include <algorithm>

namespace strix::serve {

// Only native routes whose arithmetic is width invariant bind this setting.
[[nodiscard]] bool wide_cohort_rows_enabled();

// An explicitly selected native-pass route owns its geometry. Other routes
// use the common switch, including the legacy split comparison arm.
[[nodiscard]] inline bool wide_cohort_rows_enabled(bool native_pass_selected) {
    return native_pass_selected || wide_cohort_rows_enabled();
}

[[nodiscard]] constexpr unsigned cohort_window_rows(unsigned slots, unsigned rows_per_slot, unsigned capacity) noexcept {
    const auto limit = std::min(capacity, exec::kCohortTableMaxRows);
    return rows_per_slot != 0U && slots > limit / rows_per_slot ? limit : slots * rows_per_slot;
}

}  // namespace strix::serve
