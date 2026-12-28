#pragma once
#include <cuda_bf16.h>
#include "nvfp4_mma.cuh"
#include "../../ptx.cuh"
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
template<unsigned Fragments=2, bool Transpose=false, bool Prefetch=false>
__global__ void fractional_rows(const unsigned char* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts) {
    unsigned lane=threadIdx.x%32, g=lane/4, t=lane%4;
    constexpr unsigned channels=Transpose ? 8 : 16;
    unsigned n=gridDim.x*4*channels, first=(blockIdx.x*4+threadIdx.x/32)*channels, a=first+g;
    unsigned k=width/parts;
    static_assert(Fragments==1 || Fragments==2);
    float d[Transpose?1:Fragments][4]{};
    for (unsigned p=0; p<parts; ++p) {
        // Issue the next group's vector and metadata loads before consuming
        // the current one. The final group never reads beyond its panel.
        struct Group {
            uint4 lo[2],hi[2];
            __half s0,o0,s1,o1;
        };
        auto load_group=[&](unsigned base) {
            unsigned i=(p*n+a)*k+base;
            auto panel=reinterpret_cast<const uint4*>(codes+i/2)+t;
            auto upper=panel+(Transpose?0:k/4);
            unsigned other=(i+(Transpose?0:8*k))/256;
            return Group{{panel[0],panel[4]},{upper[0],upper[4]},
                         scales[i/256],offsets[i/256],scales[other],offsets[other]};
        };
        Group next{};
        if constexpr (Prefetch) next=load_group(0);
        for (unsigned base=0; base<k; base+=256) {
            Group current=next;
            unsigned i=(p*n+a)*k+base;
            if constexpr (Prefetch) {
                if (base+256<k) next=load_group(base+256);
            } else {
                unsigned other=(i+(Transpose?0:8*k))/256;
                current.s0=scales[i/256];
                current.o0=offsets[i/256];
                current.s1=scales[other];
                current.o1=offsets[other];
            }
            float s0=__half2float(current.s0), o0=__half2float(current.o0);
            float s1=__half2float(current.s1), o1=__half2float(current.o1);
            for (unsigned half_k=0; half_k<256; half_k+=128) {
                auto panel=reinterpret_cast<const uint4*>(codes+(i+half_k)/2);
                uint4 lo=Prefetch?current.lo[half_k/128]:panel[t];
                uint4 hi=Prefetch?current.hi[half_k/128]:panel[t+(Transpose?0:k/4)];
                unsigned low[]={lo.x,lo.y,lo.z,lo.w}, high[]={hi.x,hi.y,hi.z,hi.w};
#pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    unsigned src=j/2, index=2*(j%2);
                    unsigned w0=fractional_pair(low[index],src,t,s0,o0);
                    unsigned w1=fractional_pair(high[index],src,t,s1,o1);
                    unsigned w2=fractional_pair(low[index+1],src,t,s0,o0);
                    unsigned w3=fractional_pair(high[index+1],src,t,s1,o1);
                    auto load=[&](unsigned u,unsigned h) {
                        unsigned r=blockIdx.y*8*Fragments+8*u+g;
                        auto x=input+(r<rows?r:0)*width+p*k+base+half_k+j*16+2*t+h;
                        float2 v=*reinterpret_cast<const float2*>(x);
                        return bf_pair(v.x,v.y);
                    };
                    if constexpr (Transpose) {
                        // Map eight channels to B. The two A halves share
                        // registers when there are at most eight queries.
                        constexpr unsigned u=Fragments-1;
                        ptx::mma_bf16(d[0],load(0,0),load(u,0),load(0,8),load(u,8),w0,w2);
                    } else {
#pragma unroll
                        for (unsigned u=0;u<Fragments;++u)
                            ptx::mma_bf16(d[u],w0,w1,w2,w3,load(u,0),load(u,8));
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
        for (unsigned i=0; i<(Transpose?2:4); ++i) {
            if constexpr (Transpose) {
                unsigned r=blockIdx.y*8*Fragments+8*u+g;
                if (r<rows) output[r*n+first+2*t+i]=weight::scalar_float::bf16_round(d[0][2*u+i]);
            } else {
                unsigned r=blockIdx.y*8*Fragments+8*u+2*t+i%2;
                if (r<rows) output[r*n+a+8*(i/2)]=weight::scalar_float::bf16_round(d[u][i]);
            }
        }
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
