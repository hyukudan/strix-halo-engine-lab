#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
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
    void prepare(unsigned n,unsigned k,unsigned rows,const void* ws,const void* xs,size_t bytes,unsigned stride=0,
                 const void* tune_w=nullptr,const void* tune_x=nullptr,void* tune_y=nullptr,void* tune_work=nullptr,
                 cudaStream_t stream=nullptr) {
        if (handle) throw std::logic_error("FP4 plan already initialized");
        check(cublasLtCreate(&handle));
        check(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        auto set=[&](auto field,auto value) {
            check(cublasLtMatmulDescSetAttribute(op,field,&value,sizeof(value)));
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
        if (!stride) {
            set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,ws);
            set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,xs);
        }
        const auto operand=stride ? CUDA_R_16BF : CUDA_R_4F_E2M1;
        check(cublasLtMatrixLayoutCreate(&w,operand,k,n,k));
        check(cublasLtMatrixLayoutCreate(&x,operand,k,rows,k));
        check(cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,n,rows,stride?stride:n));
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        constexpr int kMaxAlgos=16;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos]{};
        int found=0;
        check(cublasLtMatmulAlgoGetHeuristic(handle,op,w,x,y,y,pref,kMaxAlgos,results,&found));
        int valid_count=0;
        int first_valid=-1;
        for (int i=0;i<found;++i) {
            if (results[i].state==CUBLAS_STATUS_SUCCESS && results[i].workspaceSize<=bytes) {
                if (first_valid<0) first_valid=i;
                ++valid_count;
            }
        }
        if (first_valid<0) throw std::runtime_error("No packed TN algorithm");
        choice=results[first_valid];
        if (valid_count>1 && tune_w && tune_x && tune_y && tune_work) {
            cudaStreamCaptureStatus cap_status=cudaStreamCaptureStatusNone;
            const cudaError_t cap_err=cudaStreamIsCapturing(stream,&cap_status);
            if (cap_err!=cudaSuccess) (void)cudaGetLastError();
            if (cap_err==cudaSuccess && cap_status==cudaStreamCaptureStatusNone) {
                cudaEvent_t ev0{}, ev1{};
                if (cudaEventCreate(&ev0)==cudaSuccess && cudaEventCreate(&ev1)==cudaSuccess) {
                    float best_ms=1e30F;
                    const float alpha=1.F, beta=0.F;
                    for (int i=0;i<found;++i) {
                        if (results[i].state!=CUBLAS_STATUS_SUCCESS || results[i].workspaceSize>bytes) continue;
                        if (cublasLtMatmul(handle,op,&alpha,tune_w,w,tune_x,x,&beta,
                                           tune_y,y,tune_y,y,&results[i].algo,tune_work,
                                           results[i].workspaceSize,stream)!=CUBLAS_STATUS_SUCCESS) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        if (cudaEventRecord(ev0,stream)!=cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        bool ok=true;
                        for (int r=0;r<3;++r) {
                            if (cublasLtMatmul(handle,op,&alpha,tune_w,w,tune_x,x,&beta,
                                               tune_y,y,tune_y,y,&results[i].algo,tune_work,
                                               results[i].workspaceSize,stream)!=CUBLAS_STATUS_SUCCESS) {
                                (void)cudaGetLastError();
                                ok=false;
                                break;
                            }
                        }
                        if (!ok) continue;
                        if (cudaEventRecord(ev1,stream)!=cudaSuccess ||
                            cudaEventSynchronize(ev1)!=cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        float ms=1e30F;
                        if (cudaEventElapsedTime(&ms,ev0,ev1)==cudaSuccess && ms<best_ms) {
                            best_ms=ms;
                            choice=results[i];
                        }
                    }
                } else {
                    (void)cudaGetLastError();
                }
                if (ev1) (void)cudaEventDestroy(ev1);
                if (ev0) (void)cudaEventDestroy(ev0);
            }
        }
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

// A block expands complete scale groups. Panels of split matrices are
// consecutive in storage, but adjacent along K in the reusable TN operand.
static __global__ void expand_stripe(const unsigned* codes,const __half* scales,const __half* offsets,
                                     uint4* dst,unsigned panel_words,unsigned parts,unsigned channels) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned src=i+blockIdx.y*channels*panel_words;
    unsigned word=codes[src];
    float scale=__half2float(scales[src/32]),offset=__half2float(offsets[src/32]);
    uint4 packed{};
    auto pair=[&](unsigned v) {
        auto lo=__float2bfloat16_rn((float(v&15)+offset)*scale);
        auto hi=__float2bfloat16_rn((float((v>>4)&15)+offset)*scale);
        return unsigned(__bfloat16_as_ushort(lo))|(unsigned(__bfloat16_as_ushort(hi))<<16);
    };
    packed=make_uint4(pair(word),pair(word>>8),pair(word>>16),pair(word>>24));
    unsigned row=i/panel_words;
    dst[(row*parts+blockIdx.y)*panel_words+i%panel_words]=packed;
}

static __global__ void narrow_input(const float* src,__nv_bfloat16* dst) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=__float2bfloat16_rn(src[i]);
}

class FractionalLtRows {
    struct Plan {
        FourLt lt;
        unsigned stripe;
    };
    std::map<std::pair<unsigned,unsigned>,Plan> plans;
    unsigned rows;
    void* work=nullptr;
    __nv_bfloat16 *weights,*input,*output;
    static constexpr size_t budget=32U<<20;
    static constexpr size_t elements=64U<<20;
public:
    FractionalLtRows(const FractionalLtRows&)=delete;
    FractionalLtRows& operator=(const FractionalLtRows&)=delete;
    FractionalLtRows(unsigned count,std::initializer_list<std::pair<unsigned,unsigned>> shapes) : rows(count) {
        size_t in=0,out=0;
        for (auto [n,k]:shapes) {
            if (!rows || rows%128 || !k || k%256 || !n || n%128 || 128ULL*k>elements)
                throw std::invalid_argument("fractional TN extent");
            auto& plan=plans[{n,k}];
            unsigned stripe=n;
            while (size_t(stripe)*k>elements || n%stripe) stripe-=128;
            plan.stripe=stripe;
            in=std::max(in,size_t(rows)*k);
            out=std::max(out,size_t(rows)*n);
        }
        auto status=cudaMalloc(&work,budget+(elements+in+out)*sizeof(__nv_bfloat16));
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        weights=static_cast<__nv_bfloat16*>(work)+budget/sizeof(__nv_bfloat16);
        input=weights+elements;
        output=input+in;
        try {
            cudaStreamCaptureStatus cap_status=cudaStreamCaptureStatusNone;
            const bool can_tune=(cudaStreamIsCapturing(nullptr,&cap_status)==cudaSuccess &&
                                 cap_status==cudaStreamCaptureStatusNone);
            if (!can_tune) (void)cudaGetLastError();
            if (can_tune) (void)cudaMemset(weights,0,(elements+in)*sizeof(__nv_bfloat16));
            for (auto& [shape,plan]:plans)
                plan.lt.prepare(plan.stripe,shape.second,rows,nullptr,nullptr,budget,shape.first,
                                can_tune?weights:nullptr,can_tune?input:nullptr,
                                can_tune?output:nullptr,can_tune?work:nullptr);
            if (can_tune) {
                status=cudaStreamSynchronize(nullptr);
                if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            }
        } catch (...) {
            cudaFree(work);
            throw;
        }
    }
    ~FractionalLtRows() { cudaFree(work); }
    bool project(const unsigned* codes,const void* scales,const __half* offsets,const float* src,float* dst,
                 unsigned n,unsigned k,unsigned count,unsigned parts,cudaStream_t stream) {
        if (count!=rows || (parts!=1 && parts!=2) || k%(256*parts)) return false;
        auto it=plans.find({n,k});
        if (it==plans.end()) return false;
        auto& plan=it->second;
        narrow_input<<<rows*k/256,256,0,stream>>>(src,input);
        unsigned panel=k/parts;
        for (unsigned j=0;j<n;j+=plan.stripe) {
            unsigned base=j*panel;
            expand_stripe<<<dim3(plan.stripe*panel/2048,parts),256,0,stream>>>(
                codes+base/8,static_cast<const __half*>(scales)+base/256,offsets+base/256,
                reinterpret_cast<uint4*>(weights),panel/8,parts,n);
            plan.lt.run(weights,input,output+j,work,stream);
        }
        widen_output<<<rows*n/256,256,0,stream>>>(output,dst);
        return true;
    }
};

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
        size_t nw=0,nx=0,ny=0,w_bytes=0,x_bytes=0;
        for (auto [n,k]:shapes) {
            if (!n || !k || !rows || n%128 || k%64 || rows%128)
                throw std::invalid_argument("FP4 tile extent");
            nw=std::max(nw,size_t(n)*k/64);
            nx=std::max(nx,size_t(rows)*k/64);
            ny=std::max(ny,size_t(n)*rows);
            w_bytes=std::max(w_bytes,size_t(n)*k/2);
            x_bytes=std::max(x_bytes,size_t(rows)*k/2);
        }
        auto status=cudaMalloc(&work,budget+(nw+nx)*sizeof(unsigned)+ny*sizeof(__nv_bfloat16));
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        ws=static_cast<unsigned*>(work)+budget/sizeof(unsigned);
        xs=ws+nw;
        bf=reinterpret_cast<__nv_bfloat16*>(xs+nx);
        void* tune_buf=nullptr;
        const size_t w_aligned=(w_bytes+255ULL)&~255ULL;
        const size_t tune_bytes=w_aligned+x_bytes;
        try {
            cudaStreamCaptureStatus cap_status=cudaStreamCaptureStatusNone;
            const bool can_tune=(cudaStreamIsCapturing(nullptr,&cap_status)==cudaSuccess &&
                                 cap_status==cudaStreamCaptureStatusNone);
            if (!can_tune) (void)cudaGetLastError();
            if (can_tune && tune_bytes>0) {
                if (cudaMalloc(&tune_buf,tune_bytes)==cudaSuccess) {
                    (void)cudaMemset(tune_buf,0,tune_bytes);
                    (void)cudaMemset(ws,0x38,nw*sizeof(unsigned));
                    (void)cudaMemset(xs,0x38,nx*sizeof(unsigned));
                } else {
                    tune_buf=nullptr;
                    (void)cudaGetLastError();
                }
            }
            const void* tune_w=tune_buf;
            const void* tune_x=tune_buf ? static_cast<const unsigned char*>(tune_buf)+w_aligned : nullptr;
            for (auto shape:shapes)
                plans[shape].prepare(shape.first,shape.second,rows,ws,xs,budget,0,
                                     tune_w,tune_x,tune_buf?static_cast<void*>(bf):nullptr,
                                     tune_buf?work:nullptr);
        } catch (...) {
            if (tune_buf) cudaFree(tune_buf);
            cudaFree(work);
            throw;
        }
        if (tune_buf) cudaFree(tune_buf);
    }
    ~FourLtRows() {
        for (auto& shape:tiled)
            for (auto& entry:shape.second) cudaFree(entry.second);
        cudaFree(work);
    }
    unsigned* prepare_scales(const void* scales,unsigned n,unsigned k,cudaStream_t stream) {
        if (!plans.contains({n,k})) return nullptr;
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
        return view;
    }
    bool project(const void* weights,const void* scales,const void* act,const void* blocks,float* out,
                 unsigned n,unsigned k,unsigned count,float global,cudaStream_t stream) {
        if (count!=rows) return false;
        auto it=plans.find({n,k});
        if (it==plans.end()) return false;
        auto view=prepare_scales(scales,n,k,stream);
        it->second.bind_weight_scales(view);
        tile_scales<<<rows/128*(k/64),128,0,stream>>>(static_cast<const unsigned*>(blocks),xs,k/64);
        it->second.run(weights,act,bf,work,stream,global);
        widen_output<<<rows*n/256,256,0,stream>>>(bf,out);
        return true;
    }
};
} // namespace strix::cuda::core::nvfp4::sm120
