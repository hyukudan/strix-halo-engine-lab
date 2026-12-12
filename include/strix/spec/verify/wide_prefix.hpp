#pragma once

#include "strix/spec/verify/greedy_prefix.hpp"

namespace strix::spec {

enum class WideCommit { restored, prefix, full };

// The wide forward has already written every row. Position-indexed storage
// beyond the frontier is invisible. All other state must be restored before
// replay. The pending decision is output only, never another teacher input.
// No predictor or output publication is allowed inside either callback.
template<class Restore, class Replay>
WideCommit commit_wide_prefix(std::span<const std::uint32_t> inputs,
                              std::span<const std::uint32_t> emitted,
                              std::size_t budget, std::span<const std::uint32_t> stops,
                              bool allow_prefix, Restore restore, Replay replay) {
    if (inputs.empty() || emitted.empty() || emitted.size() > inputs.size() ||
        greedy_verified_rows(inputs.subspan(1), emitted, budget, stops) != emitted.size()) {
        restore();
        return WideCommit::restored;
    }
    if (emitted.size() == inputs.size()) return WideCommit::full;
    restore();
    if (!allow_prefix) return WideCommit::restored;
    for (std::size_t row = 0; row < emitted.size(); ++row) {
        try {
            if (replay(row, inputs[row], emitted[row])) continue;
        } catch (...) {
            restore();
            throw;
        }
        restore();
        return WideCommit::restored;
    }
    return WideCommit::prefix;
}

}  // namespace strix::spec
