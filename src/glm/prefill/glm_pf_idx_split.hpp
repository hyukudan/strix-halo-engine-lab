#pragma once
#include "strix/env_flags.hpp"
#include "glm/rtxpf/import/glm_dims.hpp"
#include "glm/prefill/glm_pf_workspace.hpp"

namespace strix::glm::pf {
// Keep both halves on the full call's bounded-selector window schedule.
// Unaligned prefix restores can otherwise switch the low half to a different
// selector family; retain replicated selection until that cross-family order
// has a native identity gate. Counts and token order are attention operands.
constexpr bool index_split_same_selector_schedule(unsigned origin, unsigned rows) {
    const auto windows = [](std::uint64_t end) {
        const auto pools = end / kKpool;
        return pools <= kIndexerPoolWindow ? 1U : (pools + kIndexerPoolWindow - 1U) / kIndexerPoolWindow;
    };
    return windows(std::uint64_t{origin} + rows / 2U) == windows(std::uint64_t{origin} + rows);
}
// Default ON (bitwise: row ownership and byte-copy gathering only). STRIX_GLM_PF_IDX_SPLIT=0 restores the replicated
// selection; without an explicit value the master switches STRIX_GLM_BASELINE=1 and STRIX_BASELINE=1 also restore it.
inline bool index_split_default(const char* glm_baseline, const char* baseline) {
    const auto is_one = [](const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; };
    return !is_one(glm_baseline) && !is_one(baseline);
}
inline bool index_split_requested() {
    static const bool enabled = strix::envcfg::flag(
        "STRIX_GLM_PF_IDX_SPLIT", index_split_default(strix::envcfg::lookup_unrecorded("STRIX_GLM_BASELINE"),
                                                      strix::envcfg::lookup_unrecorded("STRIX_BASELINE")));
    return enabled;
}
} // namespace strix::glm::pf
