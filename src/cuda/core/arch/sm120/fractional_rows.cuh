#pragma once
#include <cuda_bf16.h>
#include "nvfp4_mma.cuh"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::cuda::core::nvfp4::sm120 {
__device__ inline unsigned bf_pair(float lo, float hi) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(hi)))<<16);
}

// Four lanes load one contiguous K128 panel per output. Broadcast a
// K8 word within the quad and select each lane's two adjacent nibbles.
__device__ inline unsigned fractional_pair(unsigned word, unsigned source, unsigned t,
                                            float scale, float offset) {
    unsigned v=__shfl_sync(0xffffffffU,word,source,4)>>(8*t);
    return bf_pair((float(v&15)+offset)*scale,(float((v>>4)&15)+offset)*scale);
}

// Reuse each weight fragment across one or two sets of eight activation rows.
// Each panel width is a multiple of the 256-element scale group.
// Split output/down matrices are stored as consecutive [N,K/parts] panels.
template<unsigned Fragments=2>
__global__ void fractional_rows(const unsigned char* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts) {
    unsigned lane=threadIdx.x%32, g=lane/4, t=lane%4;
    unsigned n=gridDim.x*64, a=blockIdx.x*64+(threadIdx.x/32)*16+g;
    unsigned k=width/parts;
    static_assert(Fragments==1 || Fragments==2);
    float d[Fragments][4]{};
    for (unsigned p=0; p<parts; ++p) {
        for (unsigned base=0; base<k; base+=256) {
            unsigned i=(p*n+a)*k+base;
            float s0=__half2float(scales[i/256]), o0=__half2float(offsets[i/256]);
            float s1=__half2float(scales[(i+8*k)/256]), o1=__half2float(offsets[(i+8*k)/256]);
            for (unsigned half_k=0; half_k<256; half_k+=128) {
                auto panel=reinterpret_cast<const uint4*>(codes+(i+half_k)/2);
                uint4 lo=panel[t], hi=panel[t+k/4];
                unsigned low[]={lo.x,lo.y,lo.z,lo.w}, high[]={hi.x,hi.y,hi.z,hi.w};
#pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    unsigned src=j/2, index=2*(j%2);
                    unsigned w0=fractional_pair(low[index],src,t,s0,o0);
                    unsigned w1=fractional_pair(high[index],src,t,s1,o1);
                    unsigned w2=fractional_pair(low[index+1],src,t,s0,o0);
                    unsigned w3=fractional_pair(high[index+1],src,t,s1,o1);
#pragma unroll
                    for (unsigned u=0; u<Fragments; ++u) {
                        unsigned r=blockIdx.y*8*Fragments+8*u+g;
                        auto x=input+(r<rows?r:0)*width+p*k+base+half_k+j*16+2*t;
                        float2 x0=*reinterpret_cast<const float2*>(x);
                        float2 x1=*reinterpret_cast<const float2*>(x+8);
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(d[u][0]), "+f"(d[u][1]), "+f"(d[u][2]), "+f"(d[u][3])
                                     : "r"(w0),"r"(w1),"r"(w2),"r"(w3),
                                       "r"(bf_pair(x0.x,x0.y)),"r"(bf_pair(x1.x,x1.y)));
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
        for (unsigned i=0; i<4; ++i) {
            unsigned r=blockIdx.y*8*Fragments+8*u+2*t+i%2;
            if (r<rows) output[r*n+a+8*(i/2)]=weight::scalar_float::bf16_round(d[u][i]);
        }
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
