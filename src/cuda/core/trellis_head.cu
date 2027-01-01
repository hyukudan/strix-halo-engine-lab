#include "trellis_head.cuh"
#include "strix/env_flags.hpp"
#include "few_row_schedule.hpp"
#include "dense/trellis_row_mma.cuh"
#include "head_argmax.cuh"
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <algorithm>

namespace strix::cuda::core::trellis_ops {
namespace {
#include "dense/trellis_projection.inl"
struct EmitChoice {  // HeadChoice words per row: token, nonfinite count, logit bits
    U32* result;
    __device__ void operator()(std::uint32_t row,const ::strix::head_argmax::Pick& p) const {
        U32* r=result+4*row;r[0]=p.index;r[1]=p.nonfinite;r[2]=__float_as_uint(p.value);
    }
};
}
std::size_t head_decoded_bytes(HeadShape shape){return std::size_t(shape.hidden)*shape.vocab*2;}
std::size_t head_workspace_bytes(HeadShape shape,unsigned rows){return ((std::size_t(rows)*shape.hidden*2+255)&~std::size_t(255))+std::size_t(rows)*shape.vocab*4;}
cudaError_t decode_head(HeadShape shape,Matrix w,U16* q,cudaStream_t s){
    if(!w.packed||!q||w.input!=shape.hidden||w.output!=shape.vocab||w.bits!=shape.bits||w.bits<3||w.bits>6||!w.input||w.input%128||!w.output||w.output%128)return cudaErrorInvalidValue;
    layer_decode<<<w.input/16*(w.output/16),256,0,s>>>(w,q);return cudaGetLastError();
}
cudaError_t enqueue_head(HeadShape shape,const HeadWeights& h,const float* x,float* logits,unsigned rows,void* ws,std::size_t bytes,cudaStream_t s){
    if(!shape.hidden||shape.hidden%128||!shape.vocab||shape.vocab%128||!h.decoded||!h.suh||!h.svh||!x||!logits||!rows||rows>64||!ws||reinterpret_cast<std::uintptr_t>(ws)%256||bytes<head_workspace_bytes(shape,rows))return cudaErrorInvalidValue;
    auto* operand=static_cast<U16*>(ws);auto* raw=reinterpret_cast<float*>(static_cast<char*>(ws)+((std::size_t(rows)*shape.hidden*2+255)&~std::size_t(255)));
    input_transform<<<(rows*(shape.hidden/128)+7)/8,256,0,s>>>(x,operand,h.suh,rows,shape.hidden);
    // Both staged schedules keep the reference's ascending FP32 FMA chain.
    static const bool fast = ::strix::envcfg::flag("STRIX_GLM_CUDA_FAST_HEAD", false, ::strix::EnvFlagMatch::exact);
    if (fast && rows <= 4 && shape.hidden % 256 == 0) {
        projection_fp32_row<<<dim3((shape.vocab+255)/256,rows),256,0,s>>>(
            nullptr,operand,h.decoded,raw,shape.hidden,shape.vocab,false);
    } else if (fast) {
        projection_fp32_tiled<<<dim3((shape.vocab+31)/32,(rows+7)/8),128,0,s>>>(
            nullptr,operand,h.decoded,raw,rows,shape.hidden,shape.vocab,false);
    } else {
        projection_reference<<<unsigned((std::size_t(rows)*shape.vocab+255)/256),256,0,s>>>(
            nullptr,operand,h.decoded,raw,rows,shape.hidden,shape.vocab,false);
    }
    output_transform<<<(rows*(shape.vocab/128)+7)/8,256,0,s>>>(raw,logits,h.svh,rows,shape.vocab);
    return cudaGetLastError();
}
std::size_t argmax_workspace_bytes(unsigned rows){return ::strix::head_argmax::workspace_bytes(rows);}
cudaError_t enqueue_argmax(const float* x,unsigned n,unsigned rows,U32* result,void* workspace,cudaStream_t s){
    if(!x||!n||!rows||rows>16||!result||!workspace)return cudaErrorInvalidValue;
    ::strix::cuda::core::head_argmax::View v;v.logits=x;v.stride=n;v.count=n;v.rows=rows;
    v.partial=static_cast<::strix::head_argmax::Pick*>(workspace);
    return ::strix::cuda::core::head_argmax::pick_rows(v,EmitChoice{result},s);
}
}
