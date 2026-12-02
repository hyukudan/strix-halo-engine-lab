#pragma once

#include "moe_core/device_grouped_plan.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/moe/expert_union.hpp"
#include "moe_core/compact_route_plan.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace strix::moe_core::grouped_decode {

// A long run of one expert is split to keep enough independent work on the grid.
// Each projection can consume the shorter tail with a smaller register tile.
inline constexpr unsigned kTileAssignments = 16U;
enum class PackedRowsMode { automatic, off, on };
inline constexpr unsigned kWidePackedMinRows = 8U;

constexpr bool admit_packed_rows(unsigned rows, PackedRowsMode mode, bool narrow_verify = false) {
    return mode != PackedRowsMode::off && rows >= (narrow_verify ? 2U : kWidePackedMinRows) &&
           rows <= exec::kCohortTableMaxRows;
}

constexpr bool narrow_verify_enabled(PackedRowsMode mode, bool hip) {
    // HIP keeps the incumbent row launch for narrow verify windows (2..7 rows) unless
    // STRIX_MOE_GROUPED_VERIFY=1 asks for the grouped plan: on gfx1151 the per-window
    // route-union cost exceeds its expert reuse at these widths (Inkling C1 served,
    // ids equal, grouped 26.2 vs incumbent 30.5 tok/s). CUDA keeps the grouped plan.
    return mode == PackedRowsMode::on || (mode == PackedRowsMode::automatic && !hip);
}

constexpr bool admit_hip_whole_expert_verify(unsigned rows, PackedRowsMode packed_mode, bool verify_window,
                                             PackedRowsMode verify_mode, bool batch_rows) {
    // At the grouped cohort crossover, keep the grouped launch even for verify windows.
    return verify_window && rows < kWidePackedMinRows && admit_packed_rows(rows, packed_mode, true) &&
           verify_mode != PackedRowsMode::off && (batch_rows || narrow_verify_enabled(verify_mode, true));
}

inline PackedRowsMode grouped_verify_mode() {
    static const auto mode = [] {
        constexpr auto* key = "STRIX_MOE_GROUPED_VERIFY";
        const char* raw = envcfg::lookup_unrecorded(key);
        const std::string_view setting = raw ? raw : "";
        if (setting == "0" || setting == "1") {
            envcfg::record(key, raw, raw);
            return setting == "0" ? PackedRowsMode::off : PackedRowsMode::on;
        }
        envcfg::record(key, raw, "auto");
        return PackedRowsMode::automatic;
    }();
    return mode;
}

inline PackedRowsMode packed_rows_mode() {
    static const auto mode = [] {
        constexpr auto* key = "STRIX_MOE_GROUPED_DECODE";
        if (!selected()) return PackedRowsMode::off;
        return env_flag_default_off(key) ? PackedRowsMode::on : PackedRowsMode::automatic;
    }();
    return mode;
}

constexpr unsigned tile_capacity(unsigned rows, unsigned top_k, unsigned experts,
                                 unsigned tile_rows = kTileAssignments) {
    return device_grouped::tile_bound(rows, top_k, experts, tile_rows);
}

// Packed expert tiles retain their weight fragment while streaming every
// assignment. Choose the largest useful height that fits the backend's
// budget. For any expert it minimizes ceil(assignments / height) weight
// traversals among the admitted heights. Zero declines the schedule.
inline constexpr std::array kExpertTileHeights{kTileAssignments, 32U, 48U};
constexpr unsigned budgeted_tile_rows(unsigned rows, std::size_t per_row_bytes, std::size_t budget_bytes) {
    if (rows == 0U || per_row_bytes == 0U) return 0U;
    const auto fit = budget_bytes / per_row_bytes;
    unsigned chosen = 0U;
    for (const unsigned height : kExpertTileHeights) {
        if (height > fit) break;
        chosen = height;
        if (height >= rows) break;
    }
    return chosen;
}

// Size the register tile from a single expert's live assignments. A compact
// descriptor with more rows streams multiple passes through the same CTA.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned nvfp4_register_rows(unsigned assignments) {
    if (assignments <= 2U) return assignments;
    return assignments <= 4U ? 4U : 8U;
}

// Specialize the HIP staged NVFP4 kernel at launch. A two-row register tile
// covers the average expert up to two assignments, including sparse C8. The
// compact descriptor still visits every assignment for skewed route loads.
constexpr unsigned hip_nvfp4_register_rows(unsigned rows, unsigned top_k, unsigned experts) {
    return std::uint64_t{rows} * top_k <= std::uint64_t{experts} * 2U ? 2U : 4U;
}

// The small decode tables have the same expert/row order in both arms.
inline bool admit(unsigned rows, unsigned min_rows) {
    return rows >= min_rows && selected();
}

// Count, tile experts, tile starts plus sentinel, rows, slots.
constexpr std::uint64_t compact_tile_bytes(unsigned rows, unsigned top_k, unsigned experts,
                                           unsigned tile_rows = kTileAssignments) {
    return (2U + 2U * std::uint64_t{tile_capacity(rows, top_k, experts, tile_rows)} +
            2U * std::uint64_t{rows} * top_k) * sizeof(unsigned);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GROUPED_DECODE_HD __host__ __device__
#else
#define STRIX_GROUPED_DECODE_HD
#endif

STRIX_GROUPED_DECODE_HD inline bool valid_route_assignment(const unsigned* ids, unsigned assignment,
                                                          unsigned top_k, unsigned first, unsigned end) {
    const unsigned expert = ids[assignment];
    if (expert < first || expert >= end) return false;
    for (unsigned prior = assignment - assignment % top_k; prior < assignment; ++prior)
        if (ids[prior] == expert) return false;
    return true;
}

#undef STRIX_GROUPED_DECODE_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
inline CompactOutput compact_tile_output(unsigned* count, unsigned rows, unsigned top_k, unsigned experts,
                                         unsigned tile_rows = kTileAssignments) {
    const unsigned capacity = tile_capacity(rows, top_k, experts, tile_rows);
    auto* tile_experts = count + 1U;
    auto* begins = tile_experts + capacity;
    auto* token_rows = begins + capacity + 1U;
    return {count, tile_experts, begins, token_rows, token_rows + rows * top_k,
            nullptr, nullptr, nullptr, 0U, tile_rows, true};
}

template<unsigned Experts, unsigned Threads, unsigned InvalidRoute>
__global__ __launch_bounds__(Threads) void checked_compact_tiles(CompactRoutes routes, CompactOutput out,
                                                               unsigned* status) {
    __shared__ unsigned invalid;
    if (threadIdx.x == 0U) invalid = 0U;
    __syncthreads();
    for (unsigned a = threadIdx.x; a < routes.assignments; a += Threads)
        if (!valid_route_assignment(routes.ids, a, routes.top_k, routes.first, routes.end))
            atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (threadIdx.x == 0U) {
            *out.count = 0U;
            out.begins[0] = 0U;
            atomicOr(status, invalid);
        }
        return;
    }
    build_compact<Experts, Threads>(routes, out);
}

namespace row_mask = ::strix::moe::expert_union;

// Fixed row-mask layout for callers with a small verify window. The tile
// sequence follows the first occurrence of each expert in the route image.
template<unsigned InvalidRoute>
__global__ __launch_bounds__(row_mask::max_assignments)
void row_mask_tiles(const unsigned* ids, unsigned rows, unsigned top_k, unsigned experts,
                    row_mask::Plan* plan, unsigned* status) {
    __shared__ unsigned firsts[row_mask::max_assignments], offsets[row_mask::max_assignments], invalid;
    __shared__ row_mask::Entry entries[row_mask::max_assignments];
    const unsigned tid = threadIdx.x, assignments = rows * top_k;
    if (tid == 0U) invalid = 0U;
    __syncthreads();
    if (tid < assignments && !valid_route_assignment(ids, tid, top_k, 0U, experts))
        atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (tid == 0U) {
            plan->header = {0U, rows, top_k, 0U};
            atomicOr(status, invalid);
        }
        return;
    }

    entries[tid].expert = 0U;
    for (unsigned r = 0; r < row_mask::max_rows; ++r) entries[tid].slot[r] = row_mask::no_slot;
    unsigned first = tid;
    if (tid < assignments) {
        for (unsigned a = 0; a < tid; ++a) {
            if (ids[a] != ids[tid]) continue;
            first = a;
            break;
        }
        firsts[tid] = first == tid;
    }
    __syncthreads();
    unsigned prefix = 0U;
    if (tid < assignments) {
        for (unsigned a = 0; a < tid; ++a) prefix += firsts[a];
        offsets[tid] = prefix;
    }
    __syncthreads();
    if (tid < assignments) {
        auto& entry = entries[offsets[first]];
        if (first == tid) entry.expert = ids[tid];
        entry.slot[tid / top_k] = static_cast<std::uint8_t>(tid % top_k);
        if (tid == assignments - 1U) plan->header = {prefix + firsts[tid], rows, top_k, 0U};
    }
    __syncthreads();
    plan->entries[tid] = entries[tid];
}

// Reference producer for a whole-expert decode table. The output follows
// the same layout and ordering as build_compact, including the inverse.
template<unsigned Experts, unsigned Threads>
__device__ void build_decode_table(const unsigned* ids, unsigned rows, unsigned top_k,
                                   CompactOutput out, bool compact) {
    static_assert(Experts <= Threads);
    const unsigned assignments = rows * top_k;
    if (compact) {
        build_compact<Experts, Threads>({ids, nullptr, assignments, top_k, 0U, Experts}, out);
        return;
    }

    __shared__ unsigned counts[Experts];
    const unsigned tid = threadIdx.x;
    if (tid < Experts) {
        unsigned count = 0;
        for (unsigned a = 0; a < assignments; ++a) count += ids[a] == tid;
        counts[tid] = count;
    }
    __syncthreads();
    if (tid == 0U) {
        unsigned tiles = 0U, pairs = 0U;
        for (unsigned expert = 0U; expert < Experts; ++expert) {
            if (counts[expert] == 0U) continue;
            out.experts[tiles] = expert;
            out.begins[tiles++] = pairs;
            pairs += counts[expert];
        }
        out.begins[tiles] = pairs;
        *out.count = tiles;
    }
    __syncthreads();
    if (tid < *out.count) {
        const unsigned expert = out.experts[tid];
        unsigned pair = out.begins[tid];
        for (unsigned a = 0; a < assignments; ++a) {
            if (ids[a] != expert) continue;
            out.rows[pair] = a / top_k;
            out.inverse[a] = pair++;
        }
    }
    __syncthreads();
}

// Both arms use the router's original combine order. The router guarantees
// the ids within a row are distinct.
__device__ inline unsigned ascending_slot(const unsigned* ids, unsigned top_k, unsigned slot) {
    unsigned rank = 0U;
    for (unsigned k = 0; k < top_k; ++k) rank += ids[k] < ids[slot];
    return rank;
}

struct Tile {
    const unsigned* rows;
    const unsigned* slots;
    unsigned expert;
    unsigned count;

    __device__ bool assignment(unsigned job, unsigned& row, unsigned& slot) const {
        row = rows[job];
        slot = slots[job];
        return true;
    }
};

__device__ inline Tile tile(const CompactOutput& plan, unsigned index) {
    if (index >= *plan.count) return {};
    const unsigned first = plan.begins[index];
    return {plan.rows + first, plan.slots + first, plan.experts[index], plan.begins[index + 1U] - first};
}

struct MaskTile {
    const row_mask::Entry* entry;
    unsigned expert;
    unsigned count;

    __device__ bool assignment(unsigned job, unsigned& row, unsigned& slot) const {
        row = job;
        slot = entry->slot[job];
        return slot != row_mask::no_slot;
    }
};

__device__ inline MaskTile tile(const row_mask::Plan* plan, unsigned index) {
    if (index >= plan->header.count) return {};
    return {plan->entries + index, plan->entries[index].expert, plan->header.rows};
}

#endif

}  // namespace strix::moe_core::grouped_decode
