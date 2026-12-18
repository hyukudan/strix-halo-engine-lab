#pragma once

#include "strix/cuda/core/decode_rows.hpp"
#include "strix/cuda/qwen_cohort_plan.hpp"
#include "strix/levers.hpp"
#include <cstdlib>

namespace strix::cuda::qwen_cohort {

inline std::uint32_t window_rows_default() {
    static const std::uint32_t rows = [] {
        const char* v = ::strix::levers::raw("STRIX_QRTX_WINDOW_ROWS");
        // default 16 with the backend's 9..16-row decode forms (core::decode_rows_max() 16), else 8: above 8 rows the
        // marginal rule (wide_measured) widens on the live acceptance; STRIX_QRTX_WINDOW_ROWS=8 keeps 8-row windows
        // (request field "window_rows" per request)
        const long def = strix::cuda::core::decode_rows_max() >= 16U ? 16L : static_cast<long>(kWindowRows);
        const long n = v ? std::strtol(v, nullptr, 10) : def;
        return static_cast<std::uint32_t>(std::clamp<long>(n, 1, static_cast<long>(kMaxCohortRows)));
    }();
    return rows;
}

// Reserve complete projection tiles. Single-session copy windows always have 16 rows.
inline std::uint32_t window_workspace_rows() {
    return (window_rows_default() + 15U) / 16U * 16U;
}

}  // namespace strix::cuda::qwen_cohort
