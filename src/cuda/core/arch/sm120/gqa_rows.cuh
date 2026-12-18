#pragma once
#include "strix/exec/gqa_step_device.hpp"

namespace strix::cuda::core::sm120 {
// Eight warps keep one query each in registers. Stage the union of
// their causal intervals, including both ends of a wrapped ring.
__global__ void causal_rows(float* q, const float* gate, const __half* cache,
                            const unsigned* start, unsigned capacity, unsigned window,
                            unsigned heads, unsigned kv, unsigned rows) {
    __shared__ __align__(16) __half tile[8][256];
    unsigned h=blockIdx.x, t=threadIdx.x%32, base=blockIdx.y*8;
    unsigned r=base+threadIdx.x/32, pos=*start+r;
    unsigned first=window && pos>=window ? pos+1-window : 0;
    unsigned begin=*start+base, end=*start+min(base+8,rows);
    if (window) begin=begin>=window ? begin+1-window : 0;
    else begin=0;
    unsigned i=(r*heads+h)*128+t;
    float a[4]{}, acc[4]{}, peak=-1e30F, denom=0;
#pragma unroll
    for (int d=0; d<4; ++d) if (r<rows) a[d]=q[i+32*d];
    for (unsigned p=begin; p<end; p+=8) {
        unsigned key=p+threadIdx.x/32;
        if (key<end) {
            unsigned j=((key%capacity)*kv+h/(heads/kv))*256;
            reinterpret_cast<uint4*>(tile[threadIdx.x/32])[t]=reinterpret_cast<const uint4*>(cache+j)[t];
        }
        __syncthreads();
        if (r<rows) {
            for (unsigned j=first>p?first-p:0; j<8 && p+j<=pos; ++j)
                exec::dense_step::accumulate_kv(a,tile[j]+t,acc,peak,denom);
        }
        __syncthreads();
    }
    if (r<rows) {
#pragma unroll
        for (int d=0; d<4; ++d) {
            unsigned col=i+32*d;
            q[col]=weight::scalar_float::bf16_round(acc[d]/denom/(1.F+expf(-gate[col])));
        }
    }
}
} // namespace strix::cuda::core::sm120
