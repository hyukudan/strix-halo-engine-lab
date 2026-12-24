#pragma once

// Resolved policy of the multi-request decode programs (strix/device/width_graphs.hpp, strix/exec/step_lanes.hpp).
// EXACT schedule change: a program replays the eager lane stages with the same bits per lane, so it is on by
// default wherever an engine binds it; the switches only choose the schedule.
//   STRIX_COHORT_GRAPHS=0            every multi-request step runs eagerly (the incumbent launch sequence)
//   STRIX_COHORT_WIDTHS=auto         reuse narrow classes, replay wide steps at their live widths
//   STRIX_COHORT_WIDTHS=exact        one program per request count
//   STRIX_COHORT_WIDTHS=classes      replay padded classes where they fit
//   STRIX_COHORT_GRAPH_OUTPUT=1      capture the output of unpadded programs where the binding supports it

#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <string_view>

namespace strix::exec {

struct CohortProgramPreparation {
    std::array<std::uint32_t, std::bit_width(kCohortTableMaxRows) + 1U> buckets{};
    unsigned count = 0U;
    unsigned scalar_captures = 0U;
    std::uint64_t advance_replays = 0U;
    std::uint64_t bytes = 0U;
    double ms = 0.0;
    const char* decline = nullptr;
};

struct CohortDecodeCapacity {
    std::uint32_t rows;
    std::uint32_t slots;
};

// A physical service limit may split an explicitly reserved cohort without
// changing its session capacity. Implicit reservations only offer one pass.
[[nodiscard]] constexpr CohortDecodeCapacity cohort_decode_capacity(
    std::uint32_t offered, std::uint32_t physical_limit, bool split_reservation) noexcept {
    const auto slots = std::min(offered, kCohortTableMaxRows);
    const auto rows = std::min(slots, physical_limit);
    return {rows, split_reservation ? slots : rows};
}

[[nodiscard]] inline std::uint32_t cuda_cohort_row_override() {
    return envcfg::number<std::uint32_t>("STRIX_CUDA_COHORT_ROWS", 0U, 1U, kCohortTableMaxRows);
}

// Physical rows of one CUDA cohort decode forward without the override. Packed rows keep their one-row bits at any
// width, so the whole admitted cohort runs as ONE forward (a 64-lane cohort split into two 32-row passes re-reads every
// weight and replays two graphs: RTX PRO Inkling C64 decode step 153-161 -> 107-109 ms, ids equal). A non-packed
// decode keeps the step width.
[[nodiscard]] constexpr std::uint32_t cuda_cohort_default_rows(bool packed_decode) noexcept {
    return packed_decode ? kCohortTableMaxRows : kStepMaskRows;
}

enum class CohortWidthMode : std::uint8_t { exact, classes, automatic };

struct CohortProgramPolicy {
    bool enabled = true;
    CohortWidthMode widths = CohortWidthMode::exact;
    bool capture_output = false;
    bool capture_padded_output = false;
    bool power_of_two_widths = false;
    bool stable_decode_epilogue = false;

    // HIP also offers automatic cohort replay when explicit step replay is off.
    [[nodiscard]] bool capture_enabled(bool step_replay, bool auto_hip_replay) const {
        return enabled && (step_replay || (auto_hip_replay && serve::forward_graphs_enabled()));
    }

    [[nodiscard]] constexpr bool capture_unpadded_output(std::uint32_t rows, std::uint32_t width) const noexcept {
        return capture_output && rows != 0U && rows == width;
    }

    [[nodiscard]] constexpr bool capture_decode_output(std::uint32_t rows, std::uint32_t width,
                                                         bool padded_head_admitted) const noexcept {
        return capture_unpadded_output(rows, width) ||
            (capture_output && capture_padded_output && padded_head_admitted && rows != 0U && rows < width);
    }

    [[nodiscard]] constexpr CohortProgramKey decode_key(std::uint32_t rows, std::uint32_t width,
        bool padded_head_admitted, bool screened, bool reads_scores, bool lowbit, bool can_advance) const noexcept {
        if (stable_decode_epilogue) {
            assert(rows != 0U && rows <= width);
            // The score consumer selects an entry. Reply transport and live count never change the captured work.
            const bool output = capture_output && (width == 1U || (capture_padded_output && padded_head_admitted));
            return {.width = width, .step = CohortStepClass::decode,
                .epilogue = reads_scores ? CohortEpilogue::scores : CohortEpilogue::picks,
                .format = static_cast<std::uint64_t>(lowbit), .capture_output = output};
        }
        const bool output = capture_decode_output(rows, width, padded_head_admitted);
        return {.width = width, .step = CohortStepClass::decode,
            .epilogue = output && screened ? CohortEpilogue::picks : CohortEpilogue::scores,
            .format = static_cast<std::uint64_t>(lowbit),
            .profile = static_cast<std::uint64_t>(can_advance && output), .capture_output = output};
    }

    [[nodiscard]] constexpr std::uint32_t last_warm_bucket(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        if (!enabled || !stable_decode_epilogue || lanes == 0U || capacity == 0U) return 0U;
        return std::min(std::bit_ceil(std::min(lanes, kCohortTableMaxRows)), std::min(capacity, kCohortTableMaxRows));
    }

    [[nodiscard]] std::uint32_t width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        return decode_width(lanes, std::min(capacity, kStepMaskRows));
    }

    [[nodiscard]] static constexpr std::uint32_t class_width(std::uint32_t rows, std::uint32_t capacity) noexcept {
        if (const auto width = serve::forward_graph_width(rows, capacity, true); width != 0U) return width;
        // A non-class capacity can still replay an unpadded cohort at its live width.
        return serve::forward_graph_width(rows, capacity, false);
    }

    // Row step of a partial wide table in automatic mode (fill or drain above kStepMaskRows rows).
    static constexpr std::uint32_t kWidePaddingStep = 8U;

    // Narrow programs reuse a class as the live count changes. A partial wide table would waste up to 31 rows in
    // the 64-row class during fill or drain; its live width instead captures one program per live count on the
    // serving thread. Automatic mode pads it to the next multiple of kWidePaddingStep (at most 7 padded rows, one
    // program per step), never past its class.
    [[nodiscard]] constexpr std::uint32_t limit_padding(std::uint32_t rows, std::uint32_t width) const noexcept {
        const bool wide_padding = width > kStepMaskRows && width > rows;
        if (widths != CohortWidthMode::automatic || !wide_padding) return width;
        const auto stepped = (rows + kWidePaddingStep - 1U) / kWidePaddingStep * kWidePaddingStep;
        return std::min(width, stepped);
    }

    [[nodiscard]] constexpr std::uint32_t decode_width(std::uint32_t lanes, std::uint32_t capacity) const noexcept {
        if (!enabled) return 0U;
        if (widths == CohortWidthMode::exact) return serve::forward_graph_width(lanes, capacity, false);
        if (power_of_two_widths && lanes != 0U && lanes <= std::min(capacity, kCohortTableMaxRows)) {
            const auto width = std::bit_ceil(lanes);
            return limit_padding(lanes, width <= capacity ? width : lanes);
        }
        return limit_padding(lanes, class_width(lanes, capacity));
    }
};

[[nodiscard]] inline std::string_view cohort_widths_name(CohortWidthMode widths) noexcept {
    switch (widths) {
    case CohortWidthMode::exact: return "exact";
    case CohortWidthMode::classes: return "classes";
    case CohortWidthMode::automatic: return "auto";
    }
    return {};
}

// Read once by the owner at construction (server-level setting; a change needs a restart).
[[nodiscard]] inline CohortProgramPolicy resolve_cohort_programs(bool padding_admitted = false) {
    CohortProgramPolicy policy;
    policy.enabled = envcfg::flag("STRIX_COHORT_GRAPHS", true);
    policy.capture_output = envcfg::flag("STRIX_COHORT_GRAPH_OUTPUT", false);
    const bool auto_admitted = padding_admitted && !policy.capture_output && serve::forward_graphs_enabled();
    const auto default_widths = auto_admitted ? CohortWidthMode::automatic : CohortWidthMode::exact;
    policy.widths = static_cast<CohortWidthMode>(
        envcfg::choice("STRIX_COHORT_WIDTHS", {"exact", "classes", "auto"}, static_cast<int>(default_widths)));
    if (!auto_admitted && policy.widths == CohortWidthMode::automatic) policy.widths = CohortWidthMode::exact;
    return policy;
}

}  // namespace strix::exec
