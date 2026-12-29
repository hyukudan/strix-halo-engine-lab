#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_W2_BUDGET_HD __host__ __device__
#else
#define STRIX_W2_BUDGET_HD
#endif

namespace strix::moe {

enum class W2Dispatch { dense_gemm, grouped_single_read, sparse_union_gather };

struct W2ReuseInput {
    std::uint64_t out_rows;
    std::uint64_t local_inter_width; // Full for EP, local shard for TP.
    std::uint64_t local_routes;      // Token-expert pairs on this rank.
    std::uint64_t unique_experts;    // Distinct local experts hit by those pairs.
    unsigned union_zero_percent;     // Columns inactive across all hits, per expert.
    double memory_gbps;              // Decimal GB/s.
    std::uint64_t handoff_bytes = 0; // Serialized link traffic on the critical path.
    double link_gbps = 0;
    unsigned sparse_min_zero_percent = 50;
    std::uint64_t dense_min_rows_per_expert = 16;
};

struct W2ReuseBudget {
    bool valid = false;
    W2Dispatch dispatch = W2Dispatch::grouped_single_read;
    std::uint64_t logical_weight_bytes = 0; // Packed codes, one read per route.
    std::uint64_t logical_scale_bytes = 0;
    std::uint64_t logical_bytes = 0;
    std::uint64_t read_weight_bytes = 0;    // Ideal single read per expert.
    std::uint64_t read_scale_bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t total_bytes = 0;          // Includes handoff.
    double transfer_ns = 0;
    double effective_reuse = 0;             // Logical GB/s divided by memory GB/s.
};

// Traffic prediction only. Dense and grouped share the same ideal read floor.
// Thresholds are adjustable heuristics. No compute, cache, overlap or launch model.
// MXFP4 lossless columns share a scale across 32 input columns per output row.
// Charge every scale block that could be touched by the live columns.
[[nodiscard]] STRIX_W2_BUDGET_HD constexpr W2ReuseBudget
w2_reuse_budget(W2ReuseInput x) noexcept {
    constexpr auto limit = UINT64_MAX;
    // Restrict rates to representable positive normal values and keep ratios finite.
    if (!x.out_rows || x.out_rows % 2 || !x.local_inter_width || x.local_inter_width % 32 ||
        !x.unique_experts || x.unique_experts > x.local_routes ||
        x.union_zero_percent > 100 || x.sparse_min_zero_percent > 100 ||
        !x.dense_min_rows_per_expert ||
        !(x.memory_gbps >= 1e-100 && x.memory_gbps <= 1e100) ||
        (x.handoff_bytes && !(x.link_gbps >= 1e-100 && x.link_gbps <= 1e100)))
        return {};

    const auto blocks = x.local_inter_width / 32;
    if (blocks > limit / 17 / x.out_rows / x.local_routes) return {};
    const auto scales = blocks * x.out_rows * x.local_routes;
    W2ReuseBudget b{};
    b.logical_scale_bytes = scales;
    b.logical_weight_bytes = scales * 16;
    b.logical_bytes = scales * 17;

    auto columns = x.local_inter_width;
    if (x.union_zero_percent && x.union_zero_percent >= x.sparse_min_zero_percent) {
        b.dispatch = W2Dispatch::sparse_union_gather;
        // Round live columns up without forming width * percent.
        columns -= (columns / 100) * x.union_zero_percent +
                   (columns % 100) * x.union_zero_percent / 100;
    } else if (x.local_routes / x.unique_experts >= x.dense_min_rows_per_expert) {
        b.dispatch = W2Dispatch::dense_gemm;
    }
    // Both planes are bounded by their checked per-route counterparts.
    const auto rows = x.out_rows * x.unique_experts;
    b.read_weight_bytes = (rows / 2) * columns;
    b.read_scale_bytes = rows * (columns < blocks ? columns : blocks);
    b.read_bytes = b.read_weight_bytes + b.read_scale_bytes;
    if (x.handoff_bytes > limit - b.read_bytes) return {};
    b.total_bytes = b.read_bytes + x.handoff_bytes;
    b.transfer_ns = static_cast<double>(b.read_bytes) / x.memory_gbps;
    if (x.handoff_bytes)
        b.transfer_ns += static_cast<double>(x.handoff_bytes) / x.link_gbps;
    // A fully skipped transfer has no defined bandwidth. Report zero.
    if (b.transfer_ns > 0)
        b.effective_reuse = (static_cast<double>(b.logical_bytes) / x.memory_gbps) /
                            b.transfer_ns;
    b.valid = true;
    return b;
}

} // namespace strix::moe

#undef STRIX_W2_BUDGET_HD
