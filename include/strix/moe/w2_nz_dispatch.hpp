#pragma once

#include <strix/env_flags.hpp>
#include <strix/moe/w2_nz_list.hpp>

namespace strix::moe {

// Nano W2 logical read crossover at mid=4096 (64.55% union).
inline constexpr unsigned w2_nz_dense_at = 2644;

// Host buffers follow NzUnionArgs. OFF leaves scratch untouched. When
// enabled, the builder signals fallback independently for each expert
// (including >32 members). Consume active slots with W2NzCursor::begin<true>.
inline NzView dispatch_w2_nz_list(NzUnionArgs args) {
    if (!envcfg::nano_w2_nz_list()) return {};
    args.dense_at = w2_nz_dense_at;
    return build_nz_union_list(args);
}

} // namespace strix::moe
