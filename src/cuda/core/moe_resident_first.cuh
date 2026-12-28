#pragma once

#include "moe_resident_routes.cuh"

namespace strix::cuda::core {
namespace {

// One acquire by the first occurrence of each id. The provider guarantees
// that a published slot stays readable until all readers of the layer join.
// Only mixed windows run a first pass. Uniform windows take the normal
// guarded path after ready (an all-hit ready is immediate).
template<class View, class Lookup>
__global__ void classify_resident(View v, Lookup lookup, std::int32_t* frozen) {
    const auto t = threadIdx.x;
    const auto n = v.rows * v.top_k;
    const auto id = t < n ? v.ids[t] : v.experts;
    bool first = id < v.experts;
    for (unsigned i = 0; first && i < t; ++i) first = v.ids[i] != id;
    const auto slot = first ? lookup(id) : -1;
    const int hits = __syncthreads_count(first && slot >= 0);
    const int misses = __syncthreads_count(first && slot < 0);
    const bool mixed = hits && misses;
    if (first) frozen[id] = mixed ? slot : -1;
}

}  // namespace

// Strict segment inspection accepts kernel nodes, not CUDA conditional nodes.
// Keep the eager topology during capture. Uniform windows publish an empty
// early union so both routed grids skip work without a host decision.
template<class View, class Lookup, class Run, class Check>
void enqueue_resident_first(View view, Lookup lookup, std::int32_t* frozen, cudaStream_t stream,
                            Run run, Check check) {
    classify_resident<<<1, 64, 0, stream>>>(view, lookup, frozen);
    check(cudaGetLastError());
    view.slot_of = frozen;
    view.abort = nullptr;  // skip negative entries without reporting absence
    check(launch_resident_routes(view, false, stream));
    run(stream);
}

}  // namespace strix::cuda::core
