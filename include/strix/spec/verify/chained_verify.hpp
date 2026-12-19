#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Shared verification & suffix-tail proposal ceiling (anchor + drafts).
// Default non-suffix paths remain at 8 rows (7 drafts); suffix-tail extension
// (STRIX_SPEC_SUFFIX_TAIL=1) can extend proposals up to 16 rows (15 drafts)
// and verify them cleanly across chained prefix-commit windows.
inline constexpr std::uint32_t kSpecDefaultVerifyRows = 8U;
inline constexpr std::uint32_t kSpecMaxVerifyRows = 16U;
inline constexpr std::uint32_t kSpecMaxDrafts = kSpecMaxVerifyRows - 1U;

// Maximum total verify rows (including anchor) admitted for suffix-tail
// extension. Defaults to kSpecMaxVerifyRows (16) when STRIX_SPEC_SUFFIX_TAIL=1;
// STRIX_SPEC_SUFFIX_MAX_ROWS=N clamps within [8, 16] for controlled A/B runs.
[[nodiscard]] inline std::uint32_t spec_suffix_max_rows() noexcept {
    static const std::uint32_t rows = [] {
        const auto raw = static_cast<std::int64_t>(
            env_number<double>("STRIX_SPEC_SUFFIX_MAX_ROWS", static_cast<double>(kSpecMaxVerifyRows)));
        if (raw <= static_cast<std::int64_t>(kSpecDefaultVerifyRows)) return kSpecDefaultVerifyRows;
        if (raw >= static_cast<std::int64_t>(kSpecMaxVerifyRows)) return kSpecMaxVerifyRows;
        return static_cast<std::uint32_t>(raw);
    }();
    return rows;
}

// Compute the draft-count ceiling for suffix-tail extension after a neural
// block proposal of up to `base_depth` drafts, respecting output budget,
// remaining context capacity, and `max_verify_rows` (clamped to 16).
[[nodiscard]] constexpr std::uint32_t compute_suffix_tail_draft_limit(
    std::uint32_t base_depth, std::uint32_t max_verify_rows,
    std::uint32_t budget, std::uint64_t remaining_context) noexcept {
    if (budget <= 1U || remaining_context <= 1U) return 0U;
    const auto capped_rows = std::min(max_verify_rows, kSpecMaxVerifyRows);
    const auto max_drafts = capped_rows > 1U ? capped_rows - 1U : 0U;
    const auto room = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        static_cast<std::uint64_t>(budget - 1U), remaining_context - 1U));
    return std::min(std::max(base_depth, max_drafts), std::min(room, kSpecMaxDrafts));
}

struct ChainedVerifyStepResult {
    std::vector<std::uint32_t> emitted;
    std::uint32_t verified = 0;
    std::uint32_t accepted = 0;
    bool stopped = false;
};

struct ChainedVerifySummary {
    std::vector<std::uint32_t> emitted;
    std::uint32_t verified = 0;
    std::uint32_t accepted = 0;
    std::uint32_t windows = 0;
    bool stopped = false;
};

// Backend-neutral chained prefix-window verification.
//
// Evaluates `[pending, candidates...]` (up to kSpecMaxDrafts = 15 candidates,
// i.e. 16 rows total) using one or more physical prefix-commit windows of width
// at most `max_window_rows` (>= 2, e.g. 8 on Qwen4-35B-A3B).
//
// Exact boundary contract between window w and window w+1:
// - Window w evaluates `[current_pending, chunk_drafts...]` where
//   `chunk_drafts.size() <= max_window_rows - 1`.
// - If ANY draft in `chunk_drafts` is rejected, or EOS/budget/stop is reached,
//   verification stops immediately (window w+1 is never launched).
// - If ALL `chunk_drafts` are accepted AND a subsequent draft `next_draft`
//   exists at `offset + chunk_drafts.size()`, window w's bonus token
//   `step.emitted.back()` IS the target's decision for that position:
//     * `verified += 1` always (that draft was tested by the bonus row);
//     * if `step.emitted.back() != next_draft`: stop immediately (exact
//       correction token already emitted, window w+1 never launched);
//     * if `step.emitted.back() == next_draft`: `accepted += 1`, advance
//       `current_pending = next_draft`, `offset += chunk_drafts.size() + 1`,
//       and continue with the remaining drafts.
template <class VerifyStep>
[[nodiscard]] ChainedVerifySummary run_chained_verify(
    std::uint32_t pending, std::span<const std::uint32_t> candidates,
    std::uint32_t budget, std::span<const std::uint32_t> eos,
    std::uint32_t max_window_rows, VerifyStep&& verify_step) {
    if (max_window_rows < 2U)
        throw std::invalid_argument("chained verify requires max_window_rows >= 2");
    if (candidates.size() > kSpecMaxDrafts)
        throw std::invalid_argument("chained verify candidates exceed kSpecMaxDrafts");
    ChainedVerifySummary out;
    if (budget == 0U) return out;
    const auto is_eos = [&](std::uint32_t t) {
        return std::find(eos.begin(), eos.end(), t) != eos.end();
    };
    if (is_eos(pending)) {
        out.stopped = true;
        return out;
    }

    const std::size_t chunk_cap = static_cast<std::size_t>(max_window_rows - 1U);
    std::uint32_t current_pending = pending;
    std::size_t offset = 0;
    std::uint32_t remaining_budget = budget;

    while (remaining_budget > 0U) {
        const auto remaining = candidates.subspan(offset);
        const auto chunk = remaining.first(std::min(remaining.size(), chunk_cap));
        auto step = verify_step(current_pending, chunk, offset, remaining_budget);
        ++out.windows;
        out.verified += step.verified;
        out.accepted += step.accepted;
        out.emitted.insert(out.emitted.end(), step.emitted.begin(), step.emitted.end());
        if (step.emitted.empty() || step.stopped || step.emitted.size() >= remaining_budget ||
            is_eos(step.emitted.back())) {
            out.stopped = step.stopped || (!step.emitted.empty() && is_eos(step.emitted.back()));
            break;
        }
        // Only continue if every draft in this chunk was accepted AND there is
        // at least one more draft beyond this window.
        if (step.accepted != chunk.size() || remaining.size() <= chunk.size()) break;

        // Window's bonus token tests candidates[offset + chunk.size()].
        const std::uint32_t boundary_draft = remaining[chunk.size()];
        ++out.verified;
        if (step.emitted.back() != boundary_draft) break;

        ++out.accepted;
        current_pending = boundary_draft;
        offset += chunk.size() + 1U;
        remaining_budget -= static_cast<std::uint32_t>(step.emitted.size());
    }
    return out;
}

}  // namespace strix::spec
