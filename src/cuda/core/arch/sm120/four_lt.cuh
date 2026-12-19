#pragma once
#include <cublasLt.h>
#include <stdexcept>
#include <cuda_bf16.h>
#include <map>
#include <algorithm>
#include <initializer_list>

namespace strix::cuda::core::nvfp4::sm120 {
// FP4 TN comparison plan. Both operands require block scales in the library's
// tiled layout. A constant scale fixture is invariant under that permutation.
class FourLt {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choice{};
    static void check(cublasStatus_t status) {
        if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
    }
public:
    FourLt()=default;
    FourLt(const FourLt&)=delete;
    FourLt& operator=(const FourLt&)=delete;
    ~FourLt() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
    void prepare(unsigned n,unsigned k,unsigned rows,const void* ws,const void* xs,size_t bytes) {
        if (handle) throw std::logic_error("FP4 plan already initialized");
        check(cublasLtCreate(&handle));
        check(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        auto set=[&](auto field,auto value) {
            check(cublasLtMatmulDescSetAttribute(op,field,&value,sizeof(value)));
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
        set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,ws);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,xs);
        check(cublasLtMatrixLayoutCreate(&w,CUDA_R_4F_E2M1,k,n,k));
        check(cublasLtMatrixLayoutCreate(&x,CUDA_R_4F_E2M1,k,rows,k));
        check(cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,n,rows,n));
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        int found=0;
        check(cublasLtMatmulAlgoGetHeuristic(handle,op,w,x,y,y,pref,1,&choice,&found));
        if (!found) throw std::runtime_error("No FP4 TN algorithm");
    }
    void bind_weight_scales(const void* ptr) {
        check(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&ptr,sizeof(ptr)));
    }
    void run(const void* weights,const void* input,void* output,void* workspace,cudaStream_t stream,float alpha=1.F) {
        float beta=0.F;
        check(cublasLtMatmul(handle,op,&alpha,weights,w,input,x,&beta,output,y,output,y,
                            &choice.algo,workspace,choice.workspaceSize,stream));
    }
};

// Each word contains four adjacent scale bytes. Permute the scale view
// into 128 x 4 tiles without changing any checkpoint data or code values.
static __global__ void tile_scales(const unsigned* src,unsigned* dst,unsigned stride) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned row=i/stride, col=i%stride;
    dst[(row/128*stride+col)*128+(row%32)*4+row%128/32]=src[i];
}

static __global__ void widen_output(const __nv_bfloat16* src,float* dst) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=__bfloat162float(src[i]);
}

// One owner per stream. Prepare descriptors and transient storage before
// recording graphs. Replays share scratch but never a mutable descriptor.
class FourLtRows {
    using Shape=std::pair<unsigned,unsigned>;
    std::map<Shape,FourLt> plans;
    // Checkpoint scale arrays are immutable for this stream owner's lifetime.
    // Key by shape too, since the permutation depends on the panel stride.
    std::map<Shape,std::map<const void*,unsigned*>> tiled;
    unsigned rows;
    unsigned *ws=nullptr,*xs=nullptr;
    __nv_bfloat16* bf=nullptr;
    void* work=nullptr;
    static constexpr size_t budget=64U<<20;
public:
    FourLtRows(const FourLtRows&)=delete;
    FourLtRows& operator=(const FourLtRows&)=delete;
    FourLtRows(unsigned count,std::initializer_list<Shape> shapes) : rows(count) {
        size_t nw=0,nx=0,ny=0;
        for (auto [n,k]:shapes) {
            if (!n || !k || !rows || n%128 || k%64 || rows%128)
                throw std::invalid_argument("FP4 tile extent");
            nw=std::max(nw,size_t(n)*k/64);
            nx=std::max(nx,size_t(rows)*k/64);
            ny=std::max(ny,size_t(n)*rows);
        }
        auto status=cudaMalloc(&work,budget+(nw+nx)*sizeof(unsigned)+ny*sizeof(__nv_bfloat16));
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        ws=static_cast<unsigned*>(work)+budget/sizeof(unsigned);
        xs=ws+nw;
        bf=reinterpret_cast<__nv_bfloat16*>(xs+nx);
        try {
            for (auto shape:shapes)
                plans[shape].prepare(shape.first,shape.second,rows,ws,xs,budget);
        } catch (...) {
            cudaFree(work);
            throw;
        }
    }
    ~FourLtRows() {
        for (auto& shape:tiled)
            for (auto& entry:shape.second) cudaFree(entry.second);
        cudaFree(work);
    }
    bool project(const void* weights,const void* scales,const void* act,const void* blocks,float* out,
                 unsigned n,unsigned k,unsigned count,float global,cudaStream_t stream) {
        if (count!=rows) return false;
        auto it=plans.find({n,k});
        if (it==plans.end()) return false;
        auto& cache=tiled[{n,k}];
        auto found=cache.find(scales);
        unsigned* view=ws;
        if (found!=cache.end()) {
            view=found->second;
        } else {
            // A cold capture must remain self-contained. Only publish a
            // persistent view on eager execution, ordered before its first use.
            cudaStreamCaptureStatus state{};
            auto status=cudaStreamIsCapturing(stream,&state);
            if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            if (state==cudaStreamCaptureStatusNone) {
                auto& slot=cache[scales];
                status=cudaMallocAsync(&slot,size_t(n)*k/16,stream);
                if (status==cudaSuccess) view=slot;
                else {
                    cache.erase(scales);
                    if (status!=cudaErrorMemoryAllocation && status!=cudaErrorNotSupported)
                        throw std::runtime_error(cudaGetErrorString(status));
                    cudaGetLastError();
                }
            }
            tile_scales<<<n/128*(k/64),128,0,stream>>>(static_cast<const unsigned*>(scales),view,k/64);
        }
        it->second.bind_weight_scales(view);
        tile_scales<<<rows/128*(k/64),128,0,stream>>>(static_cast<const unsigned*>(blocks),xs,k/64);
        it->second.run(weights,act,bf,work,stream,global);
        widen_output<<<rows*n/256,256,0,stream>>>(bf,out);
        return true;
    }
};
} // namespace strix::cuda::core::nvfp4::sm120
