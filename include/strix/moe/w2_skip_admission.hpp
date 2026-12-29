#pragma once

#include <strix/moe/relu2_sparsity_stats.hpp>
#include <strix/moe/w2_column_policy.hpp>

#include <cmath>

namespace strix::moe {

struct W2SkipAdmission {
    bool ok = false;
    bool skip = false;
    double read_fraction = 1.0;
};

// bandwidth_ratio = effective skip bandwidth / dense bandwidth at this T.
// T is the shared-read bucket size, not the output width. Use history from
// the same expert and regime only. The margin is in dense-time units.
// This predicts cost only. Always derive actual skips from current masks.
[[nodiscard]] inline W2SkipAdmission w2_skip_admission(
    const Relu2SparsityStats& s, std::size_t t, double bandwidth_ratio,
    bool previously_skipping = false, double margin = 0.05) noexcept {
    if (!s.ok || !t || t > 16 || t != s.bucket_tokens || !s.union_blocks ||
        s.nonzero_union_blocks > s.union_blocks ||
        s.nonzero_union_columns < s.nonzero_union_blocks ||
        s.nonzero_union_columns / 32 + (s.nonzero_union_columns % 32 != 0) > s.nonzero_union_blocks ||
        !std::isfinite(bandwidth_ratio) || bandwidth_ratio <= 0 ||
        !(margin >= 0 && margin < 1))
        return {};

    // Two output rows give integral bytes per column. A live block
    // pays for scales once, including a partially filled final block.
    constexpr auto one = w2_block_reads(1U, 2);
    constexpr auto two = w2_block_reads(3U, 2);
    constexpr auto column = two.skipped_path - one.skipped_path;
    constexpr auto scales = one.skipped_path - column;
    const double fraction = (double(s.nonzero_union_blocks) * scales +
                             double(s.nonzero_union_columns) * column) /
                            (double(s.union_blocks) * one.dense);
    const double limit = previously_skipping ? 1 + margin : 1 - margin;
    return {true, fraction < 1 && fraction / bandwidth_ratio < limit, fraction};
}

} // namespace strix::moe
