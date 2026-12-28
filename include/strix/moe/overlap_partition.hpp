#pragma once
// Shared cost-aware MoE expert range partitioning for overlapping routed expert compute
// with concurrent TP/EP all-reduce phases.
//
// Pure host/constexpr policy (SDK-free): models per-expert execution cost as a combination of
//   (1) per-expert fixed launch/gather overhead,
//   (2) weight-bandwidth streaming cost proportional to (weight_passes * active_hidden * ridge_rows), and
//   (3) WMMA/compute work proportional to (active_rows * active_hidden),
// then finds the split index minimizing |left_cost - right_cost| across two equal-wire AR phases
// and provides cost-weighted chunk targets for multi-chunk split all-reduce pacing.

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::moe {

struct ExpertCostModel {
    std::uint64_t ridge_rows = 64U;      // weight-read bandwidth equivalent in compute rows
    std::uint64_t launch_floor = 32768U; // fixed per-active-expert launch + gather floor (hidden * row units)
    unsigned small_batch_max = 8U;       // rows <= small_batch_max use direct matvec/matmat (1 weight pass)
    unsigned row_tile = 16U;             // WMMA row-tile granularity for batched experts
    bool small_m_tiles = false;          // true when tight small-M row-wave tiles are active
};

// Number of weight-streaming row blocks (gx) for an expert with `tokens` rows.
[[nodiscard]] constexpr unsigned expert_weight_passes(
    unsigned tokens, unsigned small_batch_max = 8U, bool small_m_tiles = false) noexcept {
    if (tokens == 0U) return 0U;
    if (tokens <= small_batch_max) return 1U;
    unsigned waves = 8U;
    if (small_m_tiles) {
        if (tokens <= 16U) waves = 1U;
        else if (tokens <= 32U) waves = 2U;
        else if (tokens <= 48U) waves = 3U;
        else if (tokens <= 64U) waves = 4U;
        else if (tokens <= 80U) waves = 5U;
        else if (tokens <= 96U) waves = 6U;
        else if (tokens >= 256U) waves = 16U;
    } else {
        if (tokens <= 32U) waves = 2U;
        else if (tokens <= 64U) waves = 4U;
        else if (tokens >= 256U) waves = 16U;
    }
    const unsigned bm = 16U * waves;
    return (tokens + bm - 1U) / bm;
}

// Estimated relative GPU execution cost for one routed expert.
// Returns 0 when `tokens == 0` or `active_hidden == 0` (expert skipped).
[[nodiscard]] constexpr std::uint64_t estimate_expert_cost(
    unsigned tokens, unsigned active_hidden, const ExpertCostModel& model = {}) noexcept {
    if (tokens == 0U || active_hidden == 0U) return 0U;
    const std::uint64_t passes = expert_weight_passes(tokens, model.small_batch_max, model.small_m_tiles);
    const std::uint64_t compute_rows =
        (tokens <= model.small_batch_max || model.row_tile <= 1U)
            ? std::uint64_t(tokens)
            : ((std::uint64_t(tokens) + model.row_tile - 1U) / model.row_tile) * model.row_tile;
    return model.launch_floor + std::uint64_t(active_hidden) * (passes * model.ridge_rows + compute_rows);
}

struct TwoWayCostSplit {
    unsigned split_index = 0U;       // first range [0, split_index), second range [split_index, n)
    std::uint64_t left_cost = 0U;
    std::uint64_t right_cost = 0U;
    std::uint64_t total_cost = 0U;
};

// Choose `split_index` in [0, costs.size()] minimizing |left_cost - right_cost|.
// When total_cost > 0 and a single active expert exists, places it in the first range so it overlaps
// the already-in-flight first all-reduce. When >= 2 active experts exist, minimizes imbalance.
[[nodiscard]] constexpr TwoWayCostSplit partition_two_way_cost(
    std::span<const std::uint64_t> costs) noexcept {
    TwoWayCostSplit out{};
    const std::size_t n = costs.size();
    if (n == 0U) return out;
    std::uint64_t total = 0U;
    for (std::uint64_t c : costs) total += c;
    out.total_cost = total;
    if (total == 0U) return out;

    unsigned best_idx = 0U;
    std::uint64_t best_left = 0U;
    std::uint64_t best_diff = total;
    std::uint64_t prefix = 0U;
    for (std::size_t i = 0U; i < n; ++i) {
        prefix += costs[i];
        const std::uint64_t right = total - prefix;
        const std::uint64_t diff = prefix >= right ? (prefix - right) : (right - prefix);
        const bool better = (diff < best_diff) || (diff == best_diff && best_left == 0U && prefix > 0U);
        if (better) {
            best_diff = diff;
            best_idx = static_cast<unsigned>(i + 1U);
            best_left = prefix;
        }
    }
    out.split_index = best_idx;
    out.left_cost = best_left;
    out.right_cost = total - best_left;
    return out;
}

// Compute the inclusive cost target for chunk `chunk_idx` of `chunk_count` equal-wire chunks
// across a range of total cost `range_cost` (overflow-safe).
[[nodiscard]] constexpr std::uint64_t cost_chunk_target(
    std::uint64_t range_cost, std::size_t chunk_idx, std::size_t chunk_count) noexcept {
    if (range_cost == 0U || chunk_count == 0U) return 0U;
    const std::uint64_t num = static_cast<std::uint64_t>(chunk_idx + 1U);
    const std::uint64_t den = static_cast<std::uint64_t>(chunk_count);
    const std::uint64_t q = range_cost / den;
    const std::uint64_t r = range_cost % den;
    return q * num + (r * num) / den;
}

}  // namespace strix::moe
