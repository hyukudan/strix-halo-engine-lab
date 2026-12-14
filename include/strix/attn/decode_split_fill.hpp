#pragma once

// Batch-sized decode Split-K count (STRIX_HIP_DECODE_SPLIT_FILL, FAST/TURBO only). Backend-neutral planning: no
// device headers.
//
// Design: the split count of a decode launch (grid (splits, kv_heads, requests)) comes from the batch, not from
// the KV length, so that the launch holds `programs_per_cu` programs per compute unit. Our own implementation; the
// incumbent rule (one split per 128 keys) stays the default and the EXACT route.
//
// fill_splits is the launch count. A query position never takes more splits than it has 16-key tiles (every split
// owns at least one tile of the incumbent share rule) and never more than the Split-K workspace holds.

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SPLIT_FILL_HD __host__ __device__
#else
#define STRIX_SPLIT_FILL_HD
#endif

namespace strix::attn::split_fill {

inline constexpr unsigned kProgramsPerCu = 2U;
inline constexpr unsigned kKeyTileRows = 16U;
inline constexpr unsigned kMaxSplits = 16U;  // == attn_core::dense::kKeySplitMaxChunks (workspace cap)

// Splits of one launch: programs_per_cu x compute_units programs over (live requests x KV heads) work items,
// clamped to [1, kMaxSplits]. Zero compute units means the planner is off (returns 0). The count is whatever the
// device binding budgets in: the HIP binding passes its reported processor count, which on RDNA is the WGP count,
// half the CUs (attn_core/hip_decode_wmma.hpp, split_fill_budget_units).
STRIX_SPLIT_FILL_HD constexpr unsigned fill_splits(unsigned live_requests, unsigned kv_heads, unsigned compute_units,
                                                   unsigned programs_per_cu = kProgramsPerCu) {
    if (compute_units == 0U) return 0U;
    const unsigned long long work =
        static_cast<unsigned long long>(live_requests == 0U ? 1U : live_requests) * (kv_heads == 0U ? 1U : kv_heads);
    const unsigned long long programs = static_cast<unsigned long long>(programs_per_cu) * compute_units;
    const unsigned long long splits = programs / work;
    return splits < 1ULL ? 1U : splits > kMaxSplits ? kMaxSplits : static_cast<unsigned>(splits);
}

// Splits of one query position whose visible keys span `tiles` 16-key tiles under a launch fill of `fill`
// (fill >= 1): at least one tile per split, at most kMaxSplits.
STRIX_SPLIT_FILL_HD constexpr unsigned position_splits(unsigned tiles, unsigned fill) {
    unsigned splits = fill < tiles ? fill : tiles;
    splits = splits < kMaxSplits ? splits : kMaxSplits;
    return splits == 0U ? 1U : splits;
}

// The sequence and paged-row routes see one request's rows per call: they take the planner only when the step holds
// exactly one live request (C1). A cohort step (C8) routes its groups through these calls one by one, and a fill
// planned for one request would over-split each group; such steps keep the incumbent rule. 0 = unknown: refused.
STRIX_SPLIT_FILL_HD constexpr bool sequence_route_admits(unsigned live_requests) { return live_requests == 1U; }

}  // namespace strix::attn::split_fill

#undef STRIX_SPLIT_FILL_HD
