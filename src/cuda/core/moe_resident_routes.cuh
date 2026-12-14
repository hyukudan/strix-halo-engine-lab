#pragma once

#include "reduce.cuh"

#include <cstdint>

namespace strix::cuda::core {
namespace {

template <class View>
__device__ __forceinline__ void order_resident_row(const View& v, std::uint32_t r) {
    std::uint32_t id[16], slot[16];
    for (std::uint32_t k = 0; k < v.top_k; ++k) {
        const std::uint32_t s = r * v.top_k + k, e = v.ids[s];
        std::uint32_t a = k;
        while (a > 0U && id[a - 1U] > e) { id[a] = id[a - 1U]; slot[a] = slot[a - 1U]; --a; }
        id[a] = e; slot[a] = s;
    }
    std::uint32_t low = 0;
    for (std::uint32_t k = 0; k < v.top_k; ++k) {
        v.out.order[r * v.top_k + k] = slot[k];
        low += id[k] < v.split ? 1U : 0U;
    }
    v.out.low_counts[r] = low;
}

// the slot of a present expert e (guarded mode: abort -> guard, absent -> reported + guard)
template <class View>
__device__ __forceinline__ std::int32_t route_slot(const View& v, std::uint32_t e) {
    if (!v.abort) return v.slot_of[e];
    if (*reinterpret_cast<const volatile std::uint32_t*>(v.abort)) return v.guard_slot;
    const std::int32_t s = reinterpret_cast<const volatile std::int32_t*>(v.slot_of)[e];
    if (s >= 0) return s;
    if (v.absent_err) atomicOr(v.absent_err, 1U);
    return v.guard_slot;
}

// A second pass may exclude a frozen set of slots. Keep the per-row
// ordering independent of this predicate: combine always sees the full row.
template <class View>
struct RemainingRoutes : View {
    const std::int32_t* completed;
};

template <class View>
__device__ __forceinline__ bool route_enabled(const View& v, std::uint32_t id) {
    if (id >= v.experts) return false;
    if constexpr (requires { v.completed; }) {
        if (v.completed[id] >= 0) return false;
    }
    return v.abort || v.slot_of[id] >= 0;
}

template <class View>
__device__ __forceinline__ void resident_routes_warp(const View& v) {
    constexpr unsigned kAll = 0xffffffffU;
    const std::uint32_t lane = threadIdx.x & 31U, slots = v.rows * v.top_k;
    const std::uint32_t id = lane < slots ? v.ids[lane] : 0xffffffffU;
    const bool valid = lane < slots && route_enabled(v, id);  // guarded: every routed id
    const unsigned valid_mask = __ballot_sync(kAll, valid);
    std::uint32_t lt = 0, eqb = 0, mult = 0;
    for (std::uint32_t t = 0; t < slots; ++t) {
        const std::uint32_t idt = __shfl_sync(kAll, id, t);
        if (valid && ((valid_mask >> t) & 1U)) {
            lt += idt < id ? 1U : 0U;
            if (idt == id) {
                ++mult;
                eqb += t < lane ? 1U : 0U;
            }
        }
    }
    const bool first = valid && eqb == 0U;
    const unsigned first_mask = __ballot_sync(kAll, first);
    std::uint32_t uidx = 0;
    for (std::uint32_t t = 0; t < slots; ++t) {
        const std::uint32_t idt = __shfl_sync(kAll, id, t);
        if (valid && ((first_mask >> t) & 1U) && idt < id) ++uidx;
    }
    std::uint32_t smax = valid ? mult : 0U;
    for (unsigned d = 16U; d; d >>= 1U) {
        const std::uint32_t o = __shfl_xor_sync(kAll, smax, d);
        smax = o > smax ? o : smax;
    }
    const std::uint32_t unions = __popc(first_mask), total = __popc(valid_mask);
    if (first) {
        v.out.experts[uidx] = static_cast<std::uint32_t>(route_slot(v, id));
        v.out.begins[uidx] = lt;
    }
    if (valid) {
        v.out.rows[lt + eqb] = lane / v.top_k;
        v.out.slots[lt + eqb] = lane;
    }
    if (lane == 0U) {
        v.out.begins[unions] = total;
        v.out.counts[0] = unions;
        v.out.counts[1] = smax;
    }
    // per row: slots in ascending id, count below split (every slot, resident or not)
    if (lane < v.rows) {
        order_resident_row(v, lane);
    }
}

// Block-wide exclusive scan of one value per thread (blockDim.x a multiple of 32, <= 1024); returns the total.
template <class View>
__global__ __launch_bounds__(1024) void resident_routes_kernel(View v) {
    __shared__ std::uint32_t count[1024];
    __shared__ std::uint32_t offset_of[1024];
    __shared__ std::uint32_t warp_sums[33];
    __shared__ std::uint32_t s_max;
    const std::uint32_t slots = v.rows * v.top_k, t = threadIdx.x;
    if (t < 1024U) count[t] = 0U;
    if (t == 0U) s_max = 0U;
    __syncthreads();
    for (std::uint32_t s = t; s < slots; s += blockDim.x) {
        const std::uint32_t e = v.ids[s];
        if (route_enabled(v, e)) atomicAdd(&count[e], 1U);
    }
    __syncthreads();
    // one thread per expert id (experts <= 1024): union index and entry offset in ascending id
    const std::uint32_t c = t < v.experts ? count[t] : 0U;
    std::uint32_t present = c > 0U ? 1U : 0U, offset = c;
    if (c) atomicMax(&s_max, c);
    const std::uint32_t unions = block_exclusive_scan(present, warp_sums);
    const std::uint32_t total = block_exclusive_scan(offset, warp_sums);
    if (c) {
        v.out.experts[present] = static_cast<std::uint32_t>(route_slot(v, t));
        v.out.begins[present] = offset;
    }
    offset_of[t] = offset;
    if (t == 0U) {
        v.out.begins[unions] = total;
        v.out.counts[0] = unions;
        v.out.counts[1] = s_max;
    }
    __syncthreads();
    // fill: warp w takes experts w, w + 32, ...; each present one scans the slots in ascending order
    const std::uint32_t warp = t / 32U, lane = t & 31U, warps = blockDim.x / 32U;
    for (std::uint32_t e = warp; e < v.experts; e += warps) {
        if (count[e] == 0U) continue;
        std::uint32_t at = offset_of[e];
        for (std::uint32_t s0 = 0; s0 < slots; s0 += 32U) {
            const std::uint32_t s = s0 + lane;
            const bool match = s < slots && v.ids[s] == e;
            const unsigned ballot = __ballot_sync(0xffffffffU, match);
            if (match) {
                const std::uint32_t pos = at + __popc(ballot & ((1U << lane) - 1U));
                v.out.rows[pos] = s / v.top_k;
                v.out.slots[pos] = s;
            }
            at += __popc(ballot);
        }
    }
    // per row: slots in ascending id, count below split (every slot, resident or not)
    for (std::uint32_t r = t; r < v.rows; r += blockDim.x) {
        order_resident_row(v, r);
    }
}

// windows of at most 32 slots (decode R1..5): one warp, the same arrays
template <class View>
__global__ __launch_bounds__(32) void resident_routes_small_kernel(View v) { resident_routes_warp(v); }
}  // namespace

template <class View>
cudaError_t launch_resident_routes(const View& view, bool force_block, cudaStream_t stream) {
    if (!force_block && view.rows * view.top_k <= 32U) resident_routes_small_kernel<View><<<1, 32, 0, stream>>>(view);
    else resident_routes_kernel<View><<<1, 1024, 0, stream>>>(view);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core
