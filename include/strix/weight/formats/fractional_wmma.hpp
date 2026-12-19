#pragma once
#include "strix/weight/formats/packed_four_tile.hpp"

namespace strix::weight {
// Pack one 16-element vector in K-major order as two BF16 fragments. The
// scaled integer input can carry up to 18 significant bits. Round the
// residual to nearest even to retain the low bits as closely as possible.
__global__ void fractional_fragments(const float* x, float* packed, unsigned width) {
    unsigned base=(blockIdx.x*blockDim.x+threadIdx.x)*16;
    using Fragment = short __attribute__((ext_vector_type(16)));
    Fragment a,lo;
#pragma unroll
    for (unsigned i=0; i<16; ++i) {
        float value=x[base+i];
        unsigned hi=scalar_float::f2u(scalar_float::bf16_round(value));
        a[i]=hi>>16;
        lo[i]=scalar_float::f2u(scalar_float::bf16_round(value-scalar_float::u2f(hi)))>>16;
    }
    base=(base%width)*(gridDim.x*256/width)+base/width*16;
    __builtin_memcpy(packed+base,&a,sizeof(a));
    __builtin_memcpy(packed+base+8,&lo,sizeof(lo));
}

// Each wave owns 16 columns and reuses a decoded B fragment across
// all M panels. Adjacent row blocks share the same column range in cache.
template<unsigned Panels=1, unsigned Waves=1, bool Single=false>
__global__ void fractional_wmma(const unsigned* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts, bool round) {
#if defined(__gfx1151__)
    using Fragment = short __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    // A single row broadcasts the same activation fragment to every lane.
    // Expose uniform addresses to the compiler while preserving both WMMA
    // reductions and the independent shard sums used by verification.
    if constexpr (Single) rows=1;
    const unsigned lane=threadIdx.x%32, half_id=lane/16;
    const unsigned col=(blockIdx.x*Waves+threadIdx.x/32)*16+lane%16;
    const unsigned n=gridDim.x*Waves*16, k=width/parts;
    const unsigned first=blockIdx.y*Panels*16;
    Acc total[Panels]{};
    for (unsigned p=0; p<parts; ++p) {
        // Match independently accumulated shards before the single epilogue.
        Acc sum[Panels]{};
        const unsigned base=(p*n+col)*k;
#pragma clang loop unroll(disable)
        for (unsigned chunk=0; chunk<k; chunk+=256) {
            unsigned group=(base+chunk)/256;
            float offset=__half2float(offsets[group]), scale=__half2float(scales[group]);
            // Decode each of the 16 possible nibbles once per group.
            // Byte planes let each permute select four entries at a time.
            unsigned table[2][4]{};
#pragma unroll
            for (unsigned j=0; j<8; ++j) {
                unsigned bits=scalar_float::f2u(scalar_float::bf16_round((float(j+half_id*8)+offset)*scale));
                table[0][j/4]|=((bits>>16)&255)<<(8*(j%4));
                table[1][j/4]|=(bits>>24)<<(8*(j%4));
            }
#pragma unroll
            for (unsigned h=0; h<2; ++h) {
#pragma unroll
                for (unsigned j=0; j<2; ++j) {
                    unsigned own=table[h][j];
                    unsigned peer=__builtin_amdgcn_permlanex16(0,own,0x76543210U,0xfedcba98U,false,false);
                    table[h][j]=half_id ? peer : own;
                    table[h][j+2]=half_id ? own : peer;
                }
            }
#pragma clang loop unroll_count(Panels==1 ? 4 : 1)
            for (unsigned tile=0; tile<256; tile+=64) {
                using Words = unsigned __attribute__((ext_vector_type(4)));
                Words words;
                __builtin_memcpy(&words,codes+(base+chunk+tile)/8+half_id*4,sizeof(words));
                // Issue all four activation pairs before decoding the first
                // word. For prefill keep the live set bounded to one K step.
                Fragment primary[4], residual[4];
                if constexpr (Panels==1) {
                    const unsigned row=first+lane%16;
                    const float* x=input+(p*k+chunk+tile)*rows+(row<rows ? row : 0)*16;
#pragma unroll
                    for (unsigned u=0; u<4; ++u) {
                        __builtin_memcpy(&primary[u],x+16*u*rows,sizeof(Fragment));
                        __builtin_memcpy(&residual[u],x+16*u*rows+8,sizeof(Fragment));
                    }
                    // Compiler scheduling fence only. No wave synchronization.
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (unsigned u=0; u<4; ++u) {
                    unsigned c=chunk+tile+16*u;
                    unsigned own_word=words[(2*u+half_id)%4];
                    unsigned peer_word=__builtin_amdgcn_permlanex16(
                        0,words[(2*u+1-half_id)%4],0x76543210U,0xfedcba98U,false,false);
                    unsigned word=half_id==u/2 ? own_word : peer_word;
                    Fragment a,b,lo;
#pragma unroll
                    for (unsigned pair=0; pair<2; ++pair) {
                        unsigned idx=__builtin_amdgcn_perm(word>>4,word,pair ? 0x07030602U : 0x05010400U);
                        unsigned sel=idx&0x07070707U;
                        unsigned choose=0x03020100U | ((idx>>1)&0x04040404U);
                        unsigned plane[2];
#pragma unroll
                        for (unsigned h=0; h<2; ++h) {
                            auto t=table[h];
                            unsigned l=__builtin_amdgcn_perm(t[1],t[0],sel);
                            unsigned r=__builtin_amdgcn_perm(t[3],t[2],sel);
                            plane[h]=__builtin_amdgcn_perm(r,l,choose);
                        }
#pragma unroll
                        for (unsigned v=0; v<2; ++v) {
                            unsigned own=__builtin_amdgcn_perm(plane[1],plane[0],v ? 0x07030602U : 0x05010400U);
                            unsigned other=__builtin_amdgcn_permlanex16(0,own,0x76543210U,0xfedcba98U,false,false);
                            unsigned low=half_id ? other : own, high=half_id ? own : other;
                            __builtin_memcpy(reinterpret_cast<short*>(&b)+pair*4+v*2,&low,4);
                            __builtin_memcpy(reinterpret_cast<short*>(&b)+8+pair*4+v*2,&high,4);
                        }
                    }
#pragma unroll
                    for (unsigned m=0; m<Panels; ++m) {
                        if constexpr (Panels==1) {
                            a=primary[u];
                            lo=residual[u];
                        } else {
                            unsigned row=first+m*16+lane%16;
                            const float* x=input+(p*k+c)*rows+(row<rows ? row : 0)*16;
                            __builtin_memcpy(&a,x,sizeof(a));
                            __builtin_memcpy(&lo,x+8,sizeof(lo));
                        }
                        sum[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,sum[m]);
                        sum[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo,b,sum[m]);
                    }
                }
            }
        }
#pragma unroll
        for (unsigned m=0; m<Panels; ++m) total[m]+=sum[m];
    }
#pragma unroll
    for (unsigned m=0; m<Panels; ++m) {
#pragma unroll
        for (unsigned i=0; i<8; ++i) {
            unsigned r=first+16*m+2*i+half_id;
            float result=total[m][i];
            if (r<rows) output[r*n+col]=round ? scalar_float::bf16_round(result) : result;
        }
    }
#endif
}

inline void launch_fractional_wmma(const unsigned* codes, const __half* scales,
        const __half* offsets, const float* input, float* output, unsigned width,
        unsigned rows, unsigned parts, bool round, unsigned n, hipStream_t stream) {
    auto launch=[&]<unsigned M>() {
        fractional_wmma<M,4><<<dim3(n/64,(rows+16*M-1)/(16*M)),128,0,stream>>>(
            codes,scales,offsets,input,output,width,rows,parts,round);
    };
    if (rows==1)
        fractional_wmma<1,4,true><<<n/64,128,0,stream>>>(
            codes,scales,offsets,input,output,width,rows,parts,round);
    else if (rows>=32) launch.template operator()<4>();
    else launch.template operator()<1>();
}
} // namespace strix::weight
