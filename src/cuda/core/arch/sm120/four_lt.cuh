#pragma once
#include <cublasLt.h>
#include <stdexcept>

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
    void run(const void* weights,const void* input,void* output,void* workspace,cudaStream_t stream) {
        float alpha=1.F,beta=0.F;
        check(cublasLtMatmul(handle,op,&alpha,weights,w,input,x,&beta,output,y,output,y,
                            &choice.algo,workspace,choice.workspaceSize,stream));
    }
};
} // namespace strix::cuda::core::nvfp4::sm120
