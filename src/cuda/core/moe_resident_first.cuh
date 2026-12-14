#pragma once

#include "moe_resident_routes.cuh"

namespace strix::cuda::core {
namespace {

// One acquire by the first occurrence of each id. The provider guarantees
// that a published slot stays readable until all readers of the layer join.
// Only mixed windows run a first pass. Uniform windows take the normal
// guarded path after ready (an all-hit ready is immediate).
template<class View, class Lookup>
__global__ void classify_resident(View v, Lookup lookup, std::int32_t* frozen,
                                  unsigned long long condition, bool conditional) {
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
#if CUDART_VERSION >= 13000
    if (conditional && t == 0) cudaGraphSetConditional(condition, mixed);
#else
    (void)condition;
    (void)conditional;
#endif
}

}  // namespace

// Capture the early work in an IF body so uniform windows skip both GEMV
// grids on replay. Eager execution uses the same fixed launches with a zero
// union count for an empty pass. No device-to-host decision on either path.
template<class View, class Lookup, class Run, class Check>
void enqueue_resident_first(View view, Lookup lookup, std::int32_t* frozen, cudaStream_t stream,
                            cudaStream_t body, Run run, Check check) {
    unsigned long long condition = 0;
    bool conditional = false;
#if CUDART_VERSION >= 13000
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph = nullptr;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
    conditional = status == cudaStreamCaptureStatusActive;
    if (conditional) check(cudaGraphConditionalHandleCreate(&condition, graph));
#else
    (void)body;
#endif
    classify_resident<<<1, 64, 0, stream>>>(view, lookup, frozen, condition, conditional);
    check(cudaGetLastError());
    view.slot_of = frozen;
    view.abort = nullptr;  // skip negative entries without reporting absence
    const auto early = [&](cudaStream_t st) {
        check(launch_resident_routes(view, false, st));
        run(st);
    };
#if CUDART_VERSION >= 13000
    if (conditional) {
        const cudaGraphNode_t* deps = nullptr;
        std::size_t count = 0;
        check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, nullptr, &count));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeIf;
        params.conditional.handle = condition;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        check(cudaGraphAddNode(&node, graph, deps, nullptr, count, &params));
        check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
        check(cudaStreamBeginCaptureToGraph(body, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                            cudaStreamCaptureModeThreadLocal));
        cudaGraph_t child = nullptr;
        try {
            early(body);
        } catch (...) {
            (void)cudaStreamEndCapture(body, &child);
            throw;
        }
        check(cudaStreamEndCapture(body, &child));  // owned by the conditional node
        return;
    }
#endif
    early(stream);
}

}  // namespace strix::cuda::core
