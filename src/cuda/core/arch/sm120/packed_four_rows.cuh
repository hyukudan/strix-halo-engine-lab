#pragma once
#include "nvfp4_mma.cuh"
#include "../../ptx.cuh"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::cuda::core::nvfp4::sm120 {
// Warp computes 16 output channels by 8 activation rows per fragment. Keep the
// same K traversal and scale placement for single-token and verify graphs.
// When SplitK > 1, SplitK warps collaborate along K for the same 16 channels
// with deterministic shared-memory reduction (zero external partial buffer).
template<unsigned Fragments=1, bool Stream=false, unsigned Warps=4, unsigned SplitK=1>
__global__ void packed_rows(const unsigned* weights, const unsigned* ws,
                            const unsigned* activations, const unsigned* as,
                            float* output, unsigned width, unsigned rows, float global) {
    static_assert(Warps % SplitK == 0);
    constexpr unsigned Groups = Warps / SplitK;
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4, t=lane%4;
    unsigned grp_id=warp/SplitK, sk=warp%SplitK;
    unsigned base=(blockIdx.x*Groups+grp_id)*16;
    unsigned row=blockIdx.y*8*Fragments+g;
    unsigned a=base+g;
    unsigned n=gridDim.x*Groups*16;
    float d[Fragments][4]{};
    union SharedBuf {
        unsigned panels[Stream ? Warps : 1][2][16][36];
        float reduce[SplitK > 1 ? Groups : 1][SplitK][32][Fragments][4];
    };
    __shared__ __align__(16) SharedBuf smem;
    if constexpr (Stream) {
        // One independent K256 pipeline per warp. Read each weight row as
        // eight contiguous vectors and redistribute via ldmatrix.
        auto& panel=smem.panels[warp];
        const unsigned total_j=width/256;
        auto load=[&](unsigned j, unsigned buf) {
#pragma unroll
            for (unsigned i=0;i<16;i+=4) {
                unsigned c=i+lane/8;
                ptx::cp_async16(panel[buf][c]+4*(lane%8),
                                weights+(base+c)*(width/8)+32*j+4*(lane%8));
            }
            ptx::cp_async_commit();
        };
        if (sk<total_j) load(sk,0);
        unsigned iter=0;
        for (unsigned j=sk;j<total_j;j+=SplitK,++iter) {
            if (j+SplitK<total_j) load(j+SplitK,(iter+1)&1U);
            else ptx::cp_async_commit();
            auto s=reinterpret_cast<const uint4*>(ws)[(a+8*(lane%2))*total_j+j];
            unsigned scale[]={s.x,s.y,s.z,s.w};
            ptx::cp_async_wait<1>();
            __syncwarp();
#pragma unroll
            for (unsigned k=0;k<4;++k) {
                unsigned w[4];
                ptx::ldsm_x4(w,panel[iter&1U][lane%16]+8*k+4*(lane/16));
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
        if constexpr (SplitK > 1) ptx::cp_async_wait<0>();
    } else {
        for (unsigned j=sk; j<width/64; j+=SplitK) {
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
    if constexpr (SplitK == 1) {
#pragma unroll
        for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
            for (unsigned i=0; i<4; ++i) {
                unsigned r=(blockIdx.y*Fragments+u)*8+t*2+i%2;
                if (r<rows) output[r*n+a+8*(i/2)]=weight::scalar_float::bf16_round(d[u][i]*global);
            }
        }
    } else {
        __syncthreads();
#pragma unroll
        for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
            for (unsigned i=0; i<4; ++i)
                smem.reduce[grp_id][sk][lane][u][i]=d[u][i];
        }
        __syncthreads();
        if (sk == 0) {
#pragma unroll
            for (unsigned u=0; u<Fragments; ++u) {
#pragma unroll
                for (unsigned i=0; i<4; ++i) {
                    float sum=0.F;
#pragma unroll
                    for (unsigned kw=0; kw<SplitK; ++kw)
                        sum+=smem.reduce[grp_id][kw][lane][u][i];
                    unsigned r=(blockIdx.y*Fragments+u)*8+t*2+i%2;
                    if (r<rows) output[r*n+a+8*(i/2)]=weight::scalar_float::bf16_round(sum*global);
                }
            }
        }
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
