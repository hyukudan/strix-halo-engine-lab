#pragma once
// KDA decode rows whose slots are distinct but not consecutive (finished requests leave gaps between live slots):
// one gathered launch (glm::fast::kda_step_slots, the slot of row y read from the device slot table) instead of one
// launch per row. Each (head, row) block runs the arithmetic of the batched launch on its own slot's S / conv, the
// same bits as the per-row and consecutive forms (the shared-prep column-quad split form; one-row launches select the
// 2-barrier column-quad form, the documented bitwise twin).
// Opt-in pending the device A/B: STRIX_GLM_KDA_GATHER=N gathers chunks of at least N rows (N >= 2), 0 / unset = off.
// The batched form costs three launches (prep, producer, finalizer): a 2-row gap trades two single-row launches for
// three, an 8-row gap eight for three, so the threshold is the A/B variable.
#include <algorithm>
#include <cstdint>
#include <span>

namespace strix::glm::fast {

// True when `slots` (one chunk, row order) may take the gathered launch at threshold `min_rows` (0 = off): at least
// max(2, min_rows) rows, every slot distinct (independent recurrences, no write race), not already consecutive (the
// existing single-base launch) and within the 8-row launch bound.
[[nodiscard]] inline bool kda_gather_admits(std::span<const std::uint32_t> slots, unsigned min_rows,
                                            unsigned max_rows = 8U) {
    if (min_rows == 0U || slots.size() < std::max(2U, min_rows) || slots.size() > max_rows) return false;
    bool consecutive = true;
    for (std::size_t r = 1; r < slots.size(); ++r) consecutive = consecutive && slots[r] == slots[0] + r;
    if (consecutive) return false;
    for (std::size_t a = 0; a < slots.size(); ++a)
        for (std::size_t b = a + 1; b < slots.size(); ++b)
            if (slots[a] == slots[b]) return false;
    return true;
}

}  // namespace strix::glm::fast
