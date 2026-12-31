#pragma once

#include <cstddef>
#include <limits>

namespace strix::attn {

// Fixed-schedule E4M3 D256 decode. ctx is the largest visible key count
// (including the current token) across all rows. Pass a resolved split count.
template <unsigned MaxSplits>
struct SplitKVPlan {
    const char* error = nullptr;
    unsigned splits = 0;
    unsigned chunk = 0;
    std::size_t scalar_bytes = 0;  // each of partial_m and partial_l
    std::size_t output_bytes = 0;  // partial_o
    std::size_t workspace_bytes = 0;

    [[nodiscard]] static constexpr SplitKVPlan make(
        std::size_t head_dim, std::size_t count, std::size_t ctx,
        std::size_t heads, std::size_t rows,
        std::size_t budget = (std::numeric_limits<std::size_t>::max)()) {
        if (head_dim != 256) return {"expected D256"};
        if (!count || count > MaxSplits) return {"invalid split count"};
        if (!ctx || !heads || !rows) return {"empty decode shape"};

        // Device ceil division adds count-1 and the final warp advances by eight.
        constexpr auto limit = (std::numeric_limits<unsigned>::max)();
        if (ctx > limit - (count - 1) || ctx > limit - 7U) return {"context overflow"};
        const auto width = (ctx + count - 1) / count;

        // Empty splits still write scalar partials and retain their output stride.
        constexpr std::size_t bytes = 258 * sizeof(float);
        if (rows > (std::numeric_limits<std::size_t>::max)() / bytes / heads / count)
            return {"workspace overflow"};
        const auto entries = rows * heads * count;
        const auto total = entries * bytes;
        if (total > budget) return {"insufficient workspace"};
        const auto scalar = entries * sizeof(float);
        return {nullptr, static_cast<unsigned>(count), static_cast<unsigned>(width),
                scalar, scalar * head_dim, total};
    }
};

}  // namespace strix::attn
