#pragma once

#include "strix/env_flags.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "moe_core/device_plan.hpp"
#endif

namespace strix::moe_core::expert_batch_decode {

inline bool selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_BATCH_DECODE", true, EnvFlagMatch::exact);
    return enabled;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned slices(unsigned count, unsigned limit) {
    return count == 0U ? 0U : limit == 0U ? 1U : 1U + (count - 1U) / limit;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
struct CompactRoutes {
    const unsigned* ids;
    const unsigned* status;   // Optional. Exclude all assignments of a failed row.
    unsigned assignments, top_k;
    unsigned first, end;      // Expert interval owned by this plan.
};

struct CompactOutput {
    unsigned* count;
    unsigned* experts;
    unsigned* begins;
    unsigned* rows;
    unsigned* slots = nullptr;
    unsigned* inverse = nullptr;
    unsigned* expert_offsets = nullptr;
    unsigned* max_count = nullptr;
    unsigned expert_base = 0U;
    unsigned tile_rows = 0U;  // Zero gives one descriptor per active expert.
    bool local_slots = false;
    unsigned* short_groups = nullptr;  // count then group indices for the balanced 48-row walk
};

// One CTA owns an entire route image. Count and scan by expert; each wave
// scatters one expert at a time in token/slot order. The inverse names the
// packed pair directly, so a combine need not rank all the routes again.
template<unsigned ExpertCapacity, unsigned Threads>
__device__ void build_compact(CompactRoutes r, CompactOutput out) {
    static_assert(ExpertCapacity <= Threads && Threads % 32U == 0U && Threads <= 1024U);
    constexpr unsigned waves = Threads / 32U;
    __shared__ unsigned counts[ExpertCapacity], starts[ExpertCapacity], max_count;
    __shared__ unsigned wave_pairs[waves], wave_tiles[waves], wave_short[waves];
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    const unsigned range = r.end - r.first;
    if (tid < range) counts[tid] = 0U;
    if (tid == 0U) max_count = 0U;
    __syncthreads();

    const auto expert_at = [&](unsigned slot) {
        return !r.status || r.status[slot / r.top_k] == 0U ? r.ids[slot] : r.end;
    };
    for (unsigned slot = tid; slot < r.assignments; slot += Threads) {
        const unsigned e = expert_at(slot);
        if (e >= r.first && e < r.end) atomicAdd(counts + (e - r.first), 1U);
    }
    __syncthreads();

    const unsigned count = tid < range ? counts[tid] : 0U;
    const unsigned tiles = slices(count, out.tile_rows);
    unsigned pairs = device_plan::detail::wave_scan(count, lane);
    unsigned groups = device_plan::detail::wave_scan(tiles, lane);
    const bool cold = count != 0U && count <= 16U;
    unsigned shorts = out.short_groups ? device_plan::detail::wave_scan(cold ? 1U : 0U, lane) : 0U;
    if (lane == 31U) {
        if (out.short_groups) wave_short[wave] = shorts;
        wave_pairs[wave] = pairs;
        wave_tiles[wave] = groups;
    }
    if (out.max_count && count != 0U) atomicMax(&max_count, count);
    __syncthreads();

    for (unsigned w = 0; w < wave; ++w) {
        pairs += wave_pairs[w];
        groups += wave_tiles[w];
        if (out.short_groups) shorts += wave_short[w];
    }
    // Inclusive scan leaves word zero for the count. Cold experts have one
    // descriptor, and a balanced hot expert never contributes to this list.
    if (out.short_groups && cold) out.short_groups[shorts] = groups - 1U;
    const unsigned first = pairs - count;
    if (tid < range) {
        starts[tid] = first;
        if (out.expert_offsets) out.expert_offsets[tid] = first;
        const unsigned e = r.first + tid - out.expert_base;
        // The three-fragment walk streams the panel once per 48 rows. Distribute
        // the remainder across passes so a hot expert never has an M16 tail.
        const bool balance = out.tile_rows == 48U && tiles > 1U;
        const unsigned width = balance ? count / tiles : out.tile_rows;
        const unsigned extra = balance ? count - width * tiles : 0U;
        for (unsigned tile = 0; tile < tiles; ++tile) {
            out.experts[groups - tiles + tile] = e;
            out.begins[groups - tiles + tile] = first + tile * width + (tile < extra ? tile : extra);
        }
    }
    if (tid == Threads - 1U) {
        *out.count = groups;
        if (out.short_groups) out.short_groups[0] = shorts;
        out.begins[groups] = pairs;
        if (out.expert_offsets) out.expert_offsets[range] = pairs;
        if (out.max_count) *out.max_count = max_count;
    }
    __syncthreads();

    for (unsigned e = wave; e < range; e += waves) {
        if (counts[e] == 0U) continue;
        unsigned position = starts[e];
        for (unsigned base = 0; base < r.assignments; base += 32U) {
            const unsigned slot = base + lane;
            const bool match = slot < r.assignments && expert_at(slot) == r.first + e;
            const unsigned mask = device_plan::detail::ballot(match);
            if (match) {
                const unsigned at = position + static_cast<unsigned>(__popc(mask & ((1U << lane) - 1U)));
                out.rows[at] = slot / r.top_k;
                if (out.slots) out.slots[at] = out.local_slots ? slot % r.top_k : slot;
                if (out.inverse) out.inverse[slot] = at;
            }
            position += static_cast<unsigned>(__popc(mask));
        }
    }
    __syncthreads();
}

// Rank the original slots for a split combine; a tie retains the original slot.
__device__ inline void write_ascending_slots(const unsigned* ids, unsigned top_k, unsigned split,
                                              unsigned assignment, unsigned* order, unsigned* low_counts) {
    const unsigned slot = assignment % top_k;
    const unsigned row = assignment / top_k;
    const unsigned first = assignment - slot;
    const unsigned expert = ids[assignment];
    unsigned rank = 0U, low = 0U;
    for (unsigned k = 0; k < top_k; ++k) {
        const unsigned other = ids[first + k];
        rank += other < expert || (other == expert && k < slot);
        low += other < split;
    }
    order[first + rank] = assignment;
    if (slot == 0U) low_counts[row] = low;
}

template<unsigned MaxAssignments>
struct CompactStorage {
    unsigned count;
    unsigned experts[MaxAssignments];
    unsigned begins[MaxAssignments + 1U];
    unsigned rows[MaxAssignments];
    unsigned inverse[MaxAssignments];

    __host__ __device__ CompactOutput view() { return {&count, experts, begins, rows, nullptr, inverse}; }
};

template<unsigned Experts, unsigned Threads>
__global__ __launch_bounds__(Threads) void compact_kernel(CompactRoutes routes, CompactOutput output) {
    build_compact<Experts, Threads>(routes, output);
}

template<unsigned Experts, unsigned Threads = (Experts + 31U) / 32U * 32U>
inline auto enqueue_compact(CompactRoutes routes, CompactOutput output, device_plan::detail::Stream stream) {
    compact_kernel<Experts, Threads><<<1U, Threads, 0, stream>>>(routes, output);
    return device_plan::detail::launch_error();
}

struct CompactSplitPlan {
    const unsigned* ids;
    unsigned assignments, top_k;
    unsigned first, end, expert_base, split;
    unsigned* counts;  // Number of active experts, then the largest expert's assignment count.
    unsigned* experts;
    unsigned* begins;
    unsigned* rows;
    unsigned* slots;
    unsigned* order;
    unsigned* low_counts;
};

// Build the expert-major CSR and the stable per-row order consumed by a split combine.
template<unsigned Threads>
__device__ void build_compact_split(const CompactSplitPlan& plan) {
    build_compact<Threads, Threads>(
        {plan.ids, nullptr, plan.assignments, plan.top_k, plan.first, plan.end},
        {plan.counts, plan.experts, plan.begins, plan.rows, plan.slots, nullptr, nullptr,
         plan.counts + 1U, plan.expert_base});
    for (unsigned at = threadIdx.x; at < plan.assignments; at += Threads)
        write_ascending_slots(plan.ids, plan.top_k, plan.split, at, plan.order, plan.low_counts);
}

template<unsigned Threads>
__global__ __launch_bounds__(Threads) void compact_split_kernel(CompactSplitPlan plan) {
    build_compact_split<Threads>(plan);
}

template<unsigned Threads>
inline auto enqueue_compact_split(CompactSplitPlan plan, device_plan::detail::Stream stream) {
    compact_split_kernel<Threads><<<1U, Threads, 0, stream>>>(plan);
    return device_plan::detail::launch_error();
}

#endif

}  // namespace strix::moe_core::expert_batch_decode
