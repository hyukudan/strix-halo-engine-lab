#pragma once
#include "strix/exec/gqa_step_device.hpp"

namespace strix::cuda::core::sm120 {
// Eight warps keep two queries each in registers. Stage the union of
// their causal intervals, including both ends of a wrapped ring.
__global__ void causal_rows(float* q, const float* gate, const __half* cache,
                            const unsigned* start, unsigned capacity, unsigned window,
                            unsigned heads, unsigned kv, unsigned rows) {
    __shared__ __align__(16) __half tile[32][256];
    unsigned h=blockIdx.x, t=threadIdx.x%32, base=blockIdx.y*16;
    unsigned r=base+threadIdx.x/32, pos=*start+r;
    unsigned begin=*start+base, end=*start+min(base+16,rows);
    if (window) begin=begin>=window ? begin+1-window : 0;
    else begin=0;
    float a[2][4]{}, acc[2][4]{}, peak[2]{-1e30F,-1e30F}, denom[2]{};
#pragma unroll
    for (unsigned u=0;u<2;++u) {
        unsigned i=((r+8*u)*heads+h)*128+t;
#pragma unroll
        for (int d=0;d<4;++d) if (r+8*u<rows) a[u][d]=q[i+32*d];
    }
    for (unsigned p=begin;p<end;p+=32) {
#pragma unroll
        for (unsigned k=threadIdx.x/32;k<32;k+=8) {
            if (p+k<end) {
                unsigned j=(((p+k)%capacity)*kv+h/(heads/kv))*256;
                reinterpret_cast<uint4*>(tile[k])[t]=reinterpret_cast<const uint4*>(cache+j)[t];
            }
        }
        __syncthreads();
        for (unsigned j=0;j<32 && p+j<end;++j) {
#pragma unroll
            for (unsigned u=0;u<2;++u) {
                unsigned last=pos+8*u;
                if (r+8*u<rows && p+j<=last && (!window || last-(p+j)<window))
                    exec::dense_step::accumulate_kv(a[u],tile[j]+t,acc[u],peak[u],denom[u]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned u=0;u<2;++u) if (r+8*u<rows) {
#pragma unroll
        for (int d=0;d<4;++d) {
            unsigned col=((r+8*u)*heads+h)*128+t+32*d;
            q[col]=weight::scalar_float::bf16_round(acc[u][d]/denom[u]/(1.F+expf(-gate[col])));
        }
    }
}
} // namespace strix::cuda::core::sm120
