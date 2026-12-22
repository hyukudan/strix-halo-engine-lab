#pragma once

// Canonical single-pass weight-major MoE planner shared across all MoE engines
// (GLM, MiniMax, DS41, Nano-95B, Flash-422B).
//
// Unlike src/moe_plan.cpp::build_moe_route_plan (which throws on duplicate
// (row, expert) assignments), this is a zero-alloc, workspace-reusing,
// EP2-shardable weight-major CSR helper that accepts duplicate (row, expert)
// entries and preserves each assignment's original (row, slot, weight).
// EXACT consumers needing slot-order combine should sort/accumulate using
// entry.slot.
//
// Given arbitrary batch width R >= 0 (no hardcoded 8-row cap), top-K routing K,
// total expert count E, optional EP shard range [expert_begin, expert_end),
// flat token-major expert_ids[R * K], and optional weights[R * K], this builds
// a compact CSR plan where:
//   - active_experts[0..U) contains each active expert in [expert_begin, expert_end)
//     EXACTLY ONCE in strictly ascending expert_id order (U = true union size).
//   - offsets[0..U] gives CSR bounds into entries[] with offsets[0] == 0 and
//     offsets[U] == total_visits.
//   - entries[offsets[u]..offsets[u + 1]) holds {row, slot, weight} sorted
//     deterministically by (row, slot) so combine accumulation is reproducible.
//   - max_rows_per_expert counts assignment visits (including duplicate
//     (row, expert) entries if present).
//
// Use plan_into(workspace, ...) in hot decode loops: after workspace.reserve(...),
// repeated calls perform zero heap allocations. The next call to plan_into on
// the same workspace invalidates any previously populated view, even on error.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_WIDE_MOE_HD __host__ __device__
#else
#define STRIX_WIDE_MOE_HD
#endif

namespace strix::moe_core::wide_moe {

struct WideMoeEntry {
    std::uint32_t row = 0;
    std::uint32_t slot = 0;
    float weight = 1.0F;
};

enum class WideMoeStatus : std::uint8_t {
    ok = 0,
    zero_experts,
    invalid_range,
    overflow,
    null_expert_ids,
    expert_id_out_of_range,
};

STRIX_WIDE_MOE_HD inline constexpr const char* status_name(WideMoeStatus status) noexcept {
    switch (status) {
        case WideMoeStatus::ok: return "ok";
        case WideMoeStatus::zero_experts: return "zero_experts";
        case WideMoeStatus::invalid_range: return "invalid_range";
        case WideMoeStatus::overflow: return "overflow";
        case WideMoeStatus::null_expert_ids: return "null_expert_ids";
        case WideMoeStatus::expert_id_out_of_range: return "expert_id_out_of_range";
    }
    return "unknown";
}

STRIX_WIDE_MOE_HD inline constexpr bool checked_mul_u32(
    std::uint32_t a, std::uint32_t b, std::uint32_t& out) noexcept {
    const std::uint64_t product = std::uint64_t{a} * std::uint64_t{b};
    if (product > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    out = static_cast<std::uint32_t>(product);
    return true;
}

STRIX_WIDE_MOE_HD inline WideMoeStatus validate_inputs(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    std::uint32_t expert_begin,
    std::uint32_t expert_end,
    const std::uint32_t* expert_ids,
    std::uint32_t& total_assignments) noexcept {
    if (num_experts == 0U) {
        return WideMoeStatus::zero_experts;
    }
    if (expert_begin > expert_end || expert_end > num_experts) {
        return WideMoeStatus::invalid_range;
    }
    if ((expert_end - expert_begin) == std::numeric_limits<std::uint32_t>::max()) {
        return WideMoeStatus::overflow;
    }
    if (!checked_mul_u32(rows, top_k, total_assignments)) {
        return WideMoeStatus::overflow;
    }
    if (total_assignments > 0U && expert_ids == nullptr) {
        return WideMoeStatus::null_expert_ids;
    }
    return WideMoeStatus::ok;
}

struct WideMoePlanView {
    WideMoeStatus status = WideMoeStatus::ok;
    std::uint32_t rows = 0;
    std::uint32_t top_k = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t expert_begin = 0;
    std::uint32_t expert_end = 0;

    const std::uint32_t* active_experts = nullptr;  // length union_size
    const std::uint32_t* offsets = nullptr;         // length union_size + 1
    const WideMoeEntry* entries = nullptr;          // length total_visits

    std::uint32_t union_size = 0;
    std::uint32_t total_visits = 0;
    std::uint32_t max_rows_per_expert = 0;  // Counts visits (including duplicate (row, expert)).
    double mean_rows_per_active_expert = 0.0;

    STRIX_WIDE_MOE_HD bool ok() const noexcept {
        return status == WideMoeStatus::ok && offsets != nullptr;
    }

    STRIX_WIDE_MOE_HD constexpr std::uint32_t expert_count(std::uint32_t active_idx) const noexcept {
        return offsets[active_idx + 1U] - offsets[active_idx];
    }

    std::span<const std::uint32_t> active_expert_span() const noexcept {
        return active_experts ? std::span<const std::uint32_t>{active_experts, union_size}
                              : std::span<const std::uint32_t>{};
    }

    std::span<const std::uint32_t> offset_span() const noexcept {
        return offsets ? std::span<const std::uint32_t>{offsets, std::size_t{union_size} + 1U}
                       : std::span<const std::uint32_t>{};
    }

    std::span<const WideMoeEntry> expert_entries(std::uint32_t active_idx) const noexcept {
        const std::uint32_t begin = offsets[active_idx];
        const std::uint32_t end = offsets[active_idx + 1U];
        return {entries + begin, end - begin};
    }
};

struct WideMoePlanWorkspace {
    std::vector<std::uint32_t> counts;
    std::vector<std::uint32_t> cursors;
    std::vector<std::uint32_t> active_experts;
    std::vector<std::uint32_t> offsets;
    std::vector<WideMoeEntry> entries;

    void reserve(std::uint32_t max_rows, std::uint32_t max_top_k, std::uint32_t max_num_experts) {
        const std::size_t max_assignments = std::size_t{max_rows} * std::size_t{max_top_k};
        const std::size_t max_experts = std::size_t{max_num_experts};
        counts.reserve(max_experts);
        cursors.reserve(max_experts);
        active_experts.reserve(max_experts);
        offsets.reserve(max_experts + 1U);
        entries.reserve(max_assignments);
    }

    std::size_t max_assignments_capacity() const noexcept {
        return entries.capacity();
    }

    std::size_t max_experts_capacity() const noexcept {
        return counts.capacity();
    }
};

struct WideMoePlan {
    WideMoeStatus status = WideMoeStatus::ok;
    std::uint32_t rows = 0;
    std::uint32_t top_k = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t expert_begin = 0;
    std::uint32_t expert_end = 0;

    std::vector<std::uint32_t> active_experts;
    std::vector<std::uint32_t> offsets;
    std::vector<WideMoeEntry> entries;

    std::uint32_t union_size = 0;
    std::uint32_t total_visits = 0;
    std::uint32_t max_rows_per_expert = 0;  // Counts visits (including duplicate (row, expert)).
    double mean_rows_per_active_expert = 0.0;

    bool ok() const noexcept {
        return status == WideMoeStatus::ok && !offsets.empty();
    }

    std::span<const WideMoeEntry> expert_entries(std::uint32_t active_idx) const noexcept {
        const std::uint32_t begin = offsets[active_idx];
        const std::uint32_t end = offsets[active_idx + 1U];
        return {entries.data() + begin, end - begin};
    }

    WideMoePlanView view() const noexcept {
        WideMoePlanView v;
        v.status = status;
        v.rows = rows;
        v.top_k = top_k;
        v.num_experts = num_experts;
        v.expert_begin = expert_begin;
        v.expert_end = expert_end;
        v.active_experts = active_experts.data();
        v.offsets = offsets.data();
        v.entries = entries.data();
        v.union_size = union_size;
        v.total_visits = total_visits;
        v.max_rows_per_expert = max_rows_per_expert;
        v.mean_rows_per_active_expert = mean_rows_per_active_expert;
        return v;
    }
};

// Build a single-pass weight-major compact CSR plan for shard [expert_begin, expert_end)
// into a caller-owned workspace. Performs zero heap allocations when workspace has
// been reserved for at least (rows, top_k, expert_end - expert_begin).
// Calling plan_into again on the same workspace invalidates any previous view, even on error.
inline WideMoeStatus plan_into(
    WideMoePlanWorkspace& ws,
    WideMoePlanView& out,
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    std::uint32_t expert_begin,
    std::uint32_t expert_end,
    const std::uint32_t* expert_ids,
    const float* weights = nullptr) {
    out = WideMoePlanView{};
    out.rows = rows;
    out.top_k = top_k;
    out.num_experts = num_experts;
    out.expert_begin = expert_begin;
    out.expert_end = expert_end;

    std::uint32_t total_assignments = 0U;
    const WideMoeStatus valid = validate_inputs(
        rows, top_k, num_experts, expert_begin, expert_end, expert_ids, total_assignments);
    if (valid != WideMoeStatus::ok) {
        out.status = valid;
        return valid;
    }

    const std::uint32_t range = expert_end - expert_begin;

    // Pass 1: validate every expert_id against [0, num_experts) and count visits in shard.
    ws.counts.resize(range);
    std::fill_n(ws.counts.data(), range, 0U);

    for (std::uint32_t i = 0U; i < total_assignments; ++i) {
        const std::uint32_t eid = expert_ids[i];
        if (eid >= num_experts) {
            out.status = WideMoeStatus::expert_id_out_of_range;
            return out.status;
        }
        if (eid >= expert_begin && eid < expert_end) {
            ++ws.counts[eid - expert_begin];
        }
    }

    // Pass 2: compact active experts (strictly ascending) and compute CSR offsets.
    ws.cursors.resize(range);
    ws.active_experts.resize(range);
    ws.offsets.resize(std::size_t{range} + 1U);

    std::uint32_t union_size = 0U;
    std::uint32_t total_visits = 0U;
    std::uint32_t max_rows = 0U;

    for (std::uint32_t local = 0U; local < range; ++local) {
        const std::uint32_t count = ws.counts[local];
        if (count == 0U) {
            continue;
        }
        ws.active_experts[union_size] = expert_begin + local;
        ws.offsets[union_size] = total_visits;
        ws.cursors[local] = total_visits;
        total_visits += count;
        if (count > max_rows) {
            max_rows = count;
        }
        ++union_size;
    }
    ws.offsets[union_size] = total_visits;
    ws.active_experts.resize(union_size);
    ws.offsets.resize(std::size_t{union_size} + 1U);

    // Pass 3: scatter in ascending (row, slot) order so entries inside every active
    // expert bucket are deterministically ordered by (row, slot).
    ws.entries.resize(total_visits);
    if (total_visits > 0U) {
        std::uint32_t flat = 0U;
        for (std::uint32_t r = 0U; r < rows; ++r) {
            for (std::uint32_t s = 0U; s < top_k; ++s, ++flat) {
                const std::uint32_t eid = expert_ids[flat];
                if (eid < expert_begin || eid >= expert_end) {
                    continue;
                }
                const std::uint32_t dst = ws.cursors[eid - expert_begin]++;
                const float w = weights ? weights[flat] : 1.0F;
                ws.entries[dst] = WideMoeEntry{r, s, w};
            }
        }
    }

    out.status = WideMoeStatus::ok;
    out.active_experts = ws.active_experts.data();
    out.offsets = ws.offsets.data();
    out.entries = ws.entries.data();
    out.union_size = union_size;
    out.total_visits = total_visits;
    out.max_rows_per_expert = max_rows;
    out.mean_rows_per_active_expert =
        union_size > 0U ? static_cast<double>(total_visits) / static_cast<double>(union_size) : 0.0;
    return WideMoeStatus::ok;
}

// Convenience overload covering all experts [0, num_experts).
inline WideMoeStatus plan_into(
    WideMoePlanWorkspace& ws,
    WideMoePlanView& out,
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    const std::uint32_t* expert_ids,
    const float* weights = nullptr) {
    return plan_into(ws, out, rows, top_k, num_experts, 0U, num_experts, expert_ids, weights);
}

// Owning convenience builder for shard [expert_begin, expert_end).
inline WideMoePlan build_wide_moe_plan(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    std::uint32_t expert_begin,
    std::uint32_t expert_end,
    const std::uint32_t* expert_ids,
    const float* weights = nullptr) {
    WideMoePlanWorkspace ws;
    WideMoePlanView view;
    const WideMoeStatus status =
        plan_into(ws, view, rows, top_k, num_experts, expert_begin, expert_end, expert_ids, weights);

    WideMoePlan plan;
    plan.status = status;
    plan.rows = view.rows;
    plan.top_k = view.top_k;
    plan.num_experts = view.num_experts;
    plan.expert_begin = view.expert_begin;
    plan.expert_end = view.expert_end;
    plan.union_size = view.union_size;
    plan.total_visits = view.total_visits;
    plan.max_rows_per_expert = view.max_rows_per_expert;
    plan.mean_rows_per_active_expert = view.mean_rows_per_active_expert;
    if (status == WideMoeStatus::ok) {
        plan.active_experts = std::move(ws.active_experts);
        plan.offsets = std::move(ws.offsets);
        plan.entries = std::move(ws.entries);
    }
    return plan;
}

// Owning convenience builder covering all experts [0, num_experts).
inline WideMoePlan build_wide_moe_plan(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    const std::uint32_t* expert_ids,
    const float* weights = nullptr) {
    return build_wide_moe_plan(rows, top_k, num_experts, 0U, num_experts, expert_ids, weights);
}

// Quantify how many total expert weight reads a row-tiled engine (e.g. 8-row tile)
// performs vs a single-pass plan (whose read count equals union_size U).
// Returns 0 on invalid inputs (tile_rows == 0, num_experts == 0, overflow, out-of-range id).
inline std::size_t count_expert_reads_if_tiled(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    const std::uint32_t* expert_ids,
    std::uint32_t tile_rows,
    std::uint32_t expert_begin,
    std::uint32_t expert_end) {
    if (tile_rows == 0U) {
        return 0U;
    }
    std::uint32_t total_assignments = 0U;
    if (validate_inputs(
            rows, top_k, num_experts, expert_begin, expert_end, expert_ids, total_assignments) !=
        WideMoeStatus::ok) {
        return 0U;
    }
    if (total_assignments == 0U || expert_begin == expert_end) {
        return 0U;
    }

    const std::uint32_t range = expert_end - expert_begin;
    std::vector<std::uint32_t> seen_epoch(range, 0U);
    std::uint32_t epoch = 0U;
    std::size_t total_reads = 0U;

    for (std::uint32_t row_begin = 0U; row_begin < rows;) {
        const std::uint32_t row_end = row_begin + std::min(tile_rows, rows - row_begin);
        ++epoch;
        if (epoch == 0U) {
            std::fill(seen_epoch.begin(), seen_epoch.end(), 0U);
            epoch = 1U;
        }
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint32_t base = r * top_k;
            for (std::uint32_t s = 0U; s < top_k; ++s) {
                const std::uint32_t eid = expert_ids[base + s];
                if (eid >= num_experts) {
                    return 0U;
                }
                if (eid >= expert_begin && eid < expert_end) {
                    std::uint32_t& slot_epoch = seen_epoch[eid - expert_begin];
                    if (slot_epoch != epoch) {
                        slot_epoch = epoch;
                        ++total_reads;
                    }
                }
            }
        }
        row_begin = row_end;
    }
    return total_reads;
}

inline std::size_t count_expert_reads_if_tiled(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t num_experts,
    const std::uint32_t* expert_ids,
    std::uint32_t tile_rows) {
    return count_expert_reads_if_tiled(rows, top_k, num_experts, expert_ids, tile_rows, 0U, num_experts);
}

}  // namespace strix::moe_core::wide_moe

#undef STRIX_WIDE_MOE_HD
