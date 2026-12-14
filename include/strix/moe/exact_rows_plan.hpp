#pragma once

#include "strix/moe/slot_capacity.hpp"

#include <cstdint>

namespace strix::moe_core {

// Fused plan of the exact window union (src/moe_core/hip_moe_exact_rows.inc exact_rows_plan_kernel): one block builds
// what the clear + count + scan + fill + summary dispatches built (q51_known_rows::ExactUnionLayout). Integer work only,
// so the plan words equal the serial walk's; each expert's pair list is in ascending pair order, one of the orders the
// atomics fill produces (the pair order selects threads, never an operand order). Decode windows and cohort unions only:
// the pairs of the step sit in LDS; a larger step (prompt rows) keeps the dispatch sequence.
inline constexpr std::uint32_t exact_plan_threads = 512U;
inline constexpr std::uint32_t exact_plan_max_experts = 512U;
inline constexpr std::uint32_t exact_plan_max_pairs = 1280U;  // 128 cohort rows x top-10
[[nodiscard]] constexpr bool exact_plan_admitted(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts) noexcept {
    return rows != 0U && top_k != 0U && top_k <= moe::kMaxExpandedTopK && top_k <= experts && experts <= exact_plan_max_experts &&
        static_cast<std::uint64_t>(rows) * top_k <= exact_plan_max_pairs;
}
// Launch admission of the fused block (src/hip_moe_experts_launcher.hip exact_rows_plan). Narrow windows (at most 8 listed
// and 8 summary rows): `fused` (STRIX_MOE_EXACT_PLAN_FUSED, default on). Wide cohort unions additionally need `fused_wide`
// (STRIX_MOE_EXACT_PLAN_FUSED_WIDE, default off): with the fused block the served EXACT C8 cohort (16-row verify windows)
// accepted almost no drafts (63 vs 38 verify steps for the same ids, -23.5 % tok/s) and no receipt shows a gain of the
// fused block on any route, so the cohort keeps the dispatch sequence until a device byte fixture of the wide plan passes.
[[nodiscard]] constexpr bool exact_plan_fused_admitted(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts,
    std::uint32_t summary_rows, bool wide, bool fused, bool fused_wide) noexcept {
    if (!fused || !exact_plan_admitted(rows, top_k, experts)) return false;
    return wide ? fused_wide : rows <= 8U && summary_rows <= 8U;
}

// One touched expert's contribution to the union Summary (exact_rows_summary_kernel's loop body): n assignments of
// `unique` distinct rows, batches of at most cap = min(rows, 8) assignments. Wide unions (more than 8 rows) count
// experts with more than 8 distinct rows in the last row bucket.
struct ExactPlanExpert {
    std::uint32_t row_bucket = 0, full_batches = 0, tail = 0, batches = 0, duplicates = 0;
};
[[nodiscard]] constexpr ExactPlanExpert exact_plan_expert(std::uint32_t n, std::uint32_t unique, std::uint32_t cap,
    bool wide) noexcept {
    ExactPlanExpert out;
    out.row_bucket = (wide && unique > 8U ? 8U : unique) - 1U;
    out.full_batches = n / cap;
    out.tail = n % cap;
    out.batches = out.full_batches + (out.tail != 0U ? 1U : 0U);
    out.duplicates = n - unique;
    return out;
}
[[nodiscard]] constexpr std::uint32_t exact_plan_batch_cap(std::uint32_t summary_rows) noexcept {
    return summary_rows < 8U ? summary_rows : 8U;
}

}  // namespace strix::moe_core
