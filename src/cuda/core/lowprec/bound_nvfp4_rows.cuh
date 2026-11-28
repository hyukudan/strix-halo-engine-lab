#pragma once

#include "../arch/sm120/nvfp4.cuh"
#include "../../arch/native_nvfp4.hpp"

namespace strix::cuda::core::nvfp4 {

inline cudaError_t enqueue_bound_nvfp4_rows(const View& v,const Plan& p,void* workspace,std::size_t bytes,cudaStream_t stream) {
    Plan expected;
    try { expected=resolve(v); } catch(...) { return cudaErrorInvalidValue; }
    if(p.m!=expected.m || p.n!=expected.n || p.k!=expected.k || p.splits!=expected.splits ||
       p.route!=expected.route || p.workspace_bytes!=expected.workspace_bytes ||
       bytes<p.workspace_bytes || (p.workspace_bytes && (!workspace || reinterpret_cast<std::uintptr_t>(workspace)%256)))
        return cudaErrorInvalidValue;
    auto err=arch::native_nvfp4_status(); if(err!=cudaSuccess) return err;
    // Explicit grid limits; reject rather than silently dropping tail tiles.
    if(v.m>65535u*64u) return cudaErrorInvalidValue;
    auto* scratch=static_cast<float*>(workspace);
    if(p.route==Route::decode)
        sm120::dense<true><<<dim3((v.n-1)/64+1,1,p.splits),128,0,stream>>>(v,p,scratch);
    else sm120::dense<false><<<dim3((v.n-1)/32+1,(v.m-1)/64+1,1),128,0,stream>>>(v,p,scratch);
    err=cudaGetLastError(); if(err!=cudaSuccess) return err;
    if(p.splits>1) {
        sm120::merge<<<unsigned((std::size_t(v.m)*v.n+255)/256),256,0,stream>>>(v,p,scratch);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace strix::cuda::core::nvfp4
