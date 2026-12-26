#pragma once
#include <cuda_runtime.h>

namespace strix::cuda::core {
// Preserve invalid indices for the downstream route validator.
template<class T>
__global__ void gather_indices(const T* table, const unsigned* ids, T* out, unsigned count, unsigned limit) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        out[i] = ids[i] < limit ? table[ids[i]] : static_cast<T>(ids[i]);
}

// Preserve row and rank for weighted votes. Invalid advice is ignored by
// the consumer. Each row contributes at most one vote per route.
__global__ void filter_route_votes(unsigned* ids, unsigned count, unsigned width) {
    const unsigned i = threadIdx.x;
    const unsigned id = i < count ? ids[i] : ~0U;
    bool keep = i < width;
    for (unsigned j = 0; j < count; ++j) {
        if (ids[j] != id) continue;
        if (j / width != i / width) keep = true;
        else if (j < i) {
            keep = false;
            break;
        }
    }
    __syncthreads();
    if (i < count && !keep) ids[i] = ~0U;
}

// Single-writer mapped mailbox. The host acquires count before reading IDs.
// Never make device progress depend on the host consuming speculative data.
template<unsigned Capacity>
struct RouteMailbox {
    unsigned count;
    unsigned ids[Capacity];
};
template<unsigned Capacity>
__global__ void publish_routes(RouteMailbox<Capacity>* dst, const unsigned* ids, unsigned count) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) dst->ids[i] = ids[i];
    __syncthreads();
    if (!threadIdx.x)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&dst->count), "r"(count) : "memory");
}

// Freeze only the held IDs before a provider can republish the slot table.
template<class Lookup>
__global__ void snapshot_slots(Lookup lookup, const unsigned* ids, int* slots, unsigned count) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        slots[ids[i]] = lookup(ids[i]);
}

// Snapshot selected union groups only, using the provider's guarded lookup.
template<class Lookup, class Selection>
__global__ void snapshot_subset(Lookup lookup, const __grid_constant__ Selection selection, int* slots) {
    for (unsigned i = threadIdx.x; i < selection.groups; i += blockDim.x) {
        const unsigned id = selection.experts[selection.index[i]];
        slots[id] = lookup(id);
    }
}

// One block builds the physical union. Bit limit is the invalid-ID sentinel.
__global__ void gather_index_set(const unsigned* table, const unsigned* ids, unsigned* bits,
                                 unsigned count, unsigned limit) {
    for (unsigned i = threadIdx.x; i <= limit / 32; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const unsigned id = ids[i] < limit ? table[ids[i]] : limit;
        const unsigned bit = id < limit ? id : limit;
        atomicOr(bits + bit / 32, 1U << (bit % 32));
    }
}
}  // namespace strix::cuda::core
