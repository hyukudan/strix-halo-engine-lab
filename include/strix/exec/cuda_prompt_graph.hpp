#pragma once

#include "strix/device/runtime.hpp"
#include <cuda.h>
#include <memory>

namespace strix::exec {

// A fixed-width prompt graph owns no host uploads. All changing inputs,
// including the first position, are in stable device buffers on this stream.
// Library kernels can have a driver function but no runtime host stub.
// Inspect them in the driver domain with the same node and geometry checks.
class CudaPromptGraph {
    cudaGraphExec_t executable{};
    bool attempted=false;
    GraphRouteCounter route_counter_{};

    static bool inspect(cudaGraph_t graph) noexcept {
        void* entry=nullptr;
        if (cudaGetDriverEntryPointByVersion("cuGraphKernelNodeGetParams",&entry,CUDA_VERSION,
                                             cudaEnableDefault)!=cudaSuccess || !entry) return false;
        auto params=reinterpret_cast<decltype(&cuGraphKernelNodeGetParams)>(entry);
        size_t count=0;
        if (cudaGraphGetNodes(graph,nullptr,&count)!=cudaSuccess || !count) return false;
        auto nodes=std::unique_ptr<cudaGraphNode_t[]>(new (std::nothrow) cudaGraphNode_t[count]);
        const size_t expected=count;
        if (!nodes || cudaGraphGetNodes(graph,nodes.get(),&count)!=cudaSuccess || count!=expected) return false;
        bool kernel=false;
        for (size_t i=0;i<count;++i) {
            cudaGraphNodeType kind{};
            if (cudaGraphNodeGetType(nodes[i],&kind)!=cudaSuccess) return false;
            if (kind==cudaGraphNodeTypeMemcpy || kind==cudaGraphNodeTypeMemset ||
                kind==cudaGraphNodeTypeEmpty || kind==cudaGraphNodeTypeEventRecord ||
                kind==cudaGraphNodeTypeWaitEvent) continue;
            if (kind!=cudaGraphNodeTypeKernel) return false;
            CUDA_KERNEL_NODE_PARAMS args{};
            if (params(nodes[i],&args)!=CUDA_SUCCESS || (!args.func && !args.kern) ||
                !args.gridDimX || !args.gridDimY || !args.gridDimZ ||
                !args.blockDimX || !args.blockDimY || !args.blockDimZ) return false;
            kernel=true;
        }
        return kernel;
    }
public:
    CudaPromptGraph()=default;
    CudaPromptGraph(const CudaPromptGraph&)=delete;
    CudaPromptGraph& operator=(const CudaPromptGraph&)=delete;
    ~CudaPromptGraph() { if (executable) cudaGraphExecDestroy(executable); }

    template<class Work>
    bool try_launch(cudaStream_t stream,Work& work) {
        if (!attempted) {
            attempted=true;
            bool capturing=false;
            const GraphRecording recording;
            auto graph=device::native::record_step_graph(stream,capturing,work);
            if (graph) {
                cudaGraphExec_t candidate{};
                if (inspect(graph) && cudaGraphInstantiate(&candidate,graph,0)==cudaSuccess) {
                    executable=candidate;
                    route_counter_.installed(recording);
                }
                cudaGraphDestroy(graph);
            }
            if (!executable) cudaGetLastError();
        }
        if (!executable) return false;
        device::native::check(cudaGraphLaunch(executable,stream),"launch prompt graph");
        route_counter_.launched();
        return true;
    }
};
} // namespace strix::exec
