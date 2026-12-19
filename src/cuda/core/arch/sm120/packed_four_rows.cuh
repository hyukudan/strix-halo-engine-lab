#pragma once
#include "nvfp4_mma.cuh"
#include "../../ptx.cuh"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::cuda::core::nvfp4::sm120 {
// Warp computes 16 output channels by 8 activation rows per fragment. Keep the
// same K traversal and scale placement for single-token and verify graphs.
template<unsigned Fragments=1, bool Stream=false, unsigned Warps=4>
__global__ void packed_rows(const unsigned* weights, const unsigned* ws,
                            const unsigned* activations, const unsigned* as,
                            float* output, unsigned width, unsigned rows, float global) {
    unsigned lane=threadIdx.x%32, g=lane/4, t=lane%4;
    unsigned base=blockIdx.x*Warps*16+(threadIdx.x/32)*16;
    unsigned row=blockIdx.y*8*Fragments+g;
    unsigned a=base+g;
    float d[Fragments][4]{};
    if constexpr (Stream) {
        // One independent K256 pipeline per warp. Read each weight row as
        // eight contiguous vectors and redistribute via ldmatrix.
        __shared__ __align__(16) unsigned panels[Warps][2][16][36];
        auto& panel=panels[threadIdx.x/32];
        auto load=[&](unsigned j) {
#pragma unroll
            for (unsigned i=0;i<16;i+=4) {
                unsigned c=i+lane/8;
                ptx::cp_async16(panel[j%2][c]+4*(lane%8),
                                weights+(base+c)*(width/8)+32*j+4*(lane%8));
            }
            ptx::cp_async_commit();
        };
        load(0);
        for (unsigned j=0;j<width/256;++j) {
            if (j+1<width/256) load(j+1);
            else ptx::cp_async_commit();
            auto s=reinterpret_cast<const uint4*>(ws)[(a+8*(lane%2))*(width/256)+j];
            unsigned scale[]={s.x,s.y,s.z,s.w};
            ptx::cp_async_wait<1>();
            __syncwarp();
#pragma unroll
            for (unsigned k=0;k<4;++k) {
                unsigned w[4];
                ptx::ldsm_x4(w,panel[j%2][lane%16]+8*k+4*(lane/16));
#pragma unroll
                for (unsigned u=0;u<Fragments;++u) {
                    unsigned b=row+8*u<rows?row+8*u:0;
                    auto x=activations+b*(width/8)+32*j+8*k+t;
                    unsigned sb=as[b*(width/64)+4*j+k];
                    mma_detail::m16n8k64(d[u],w[0],w[1],w[2],w[3],x[0],x[4],scale[k],sb);
                }
            }
            __syncwarp();
        }
    } else {
        for (unsigned j=0; j<width/64; ++j) {
            auto w=weights+a*(width/8)+j*8+t;
            auto y=w+width;
            unsigned sa=ws[(a+8*(lane%2))*(width/64)+j];
            unsigned w0=w[0], w1=y[0], w2=w[4], w3=y[4];
#pragma unroll
            for (unsigned u=0; u<Fragments; ++u) {
                unsigned b=row+8*u<rows?row+8*u:0;
                auto x=activations+b*(width/8)+j*8+t;
                unsigned sb=as[b*(width/64)+j];
                mma_detail::m16n8k64(d[u],w0,w1,w2,w3,x[0],x[4],sa,sb);
            }
        }
    }
#pragma unroll
    for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
        for (unsigned i=0; i<4; ++i) {
            unsigned r=(blockIdx.y*Fragments+u)*8+t*2+i%2;
            if (r<rows) output[r*(gridDim.x*Warps*16)+a+8*(i/2)]=weight::scalar_float::bf16_round(d[u][i]*global);
        }
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
