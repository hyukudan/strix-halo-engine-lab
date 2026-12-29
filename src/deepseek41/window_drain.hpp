#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>

namespace strix::deepseek41 {

struct WindowPolicy {
    bool slab_stream;
    unsigned drain_mask;  // 1 before windows, 2 after. Stream events remain mandatory on lanes.
};

inline WindowPolicy window_policy(std::uint32_t rows, bool timing) {
    const bool slab = rows >= 64U;
    if (timing) return {slab, 0U};
    return {slab, envcfg::number<unsigned>("STRIX_DS41_PREFILL_WINDOW_DRAIN", slab ? 0U : 1U, 0U, 3U)};
}

} // namespace strix::deepseek41
