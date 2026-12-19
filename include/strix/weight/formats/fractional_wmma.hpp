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
template<unsigned Panels=1, unsigned Waves=1>
__global__ void fractional_wmma(const unsigned* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts, bool round) {
#if defined(__gfx1151__)
    using Fragment = short __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    const unsigned lane=threadIdx.x%32, half_id=lane/16;
    const unsigned col=(blockIdx.x*Waves+threadIdx.x/32)*16+lane%16;
    const unsigned n=gridDim.x*Waves*16, k=width/parts;
    const unsigned first=blockIdx.y*Panels*16;
    Acc sum[Panels]{};
    for (unsigned p=0; p<parts; ++p) {
        const unsigned base=(p*n+col)*k;
#pragma clang loop unroll(disable)
        for (unsigned chunk=0; chunk<k; chunk+=64) {
            unsigned group=(base+chunk)/256;
            float offset=__half2float(offsets[group]), scale=__half2float(scales[group]);
            using Words = unsigned __attribute__((ext_vector_type(4)));
            Words words;
            __builtin_memcpy(&words,codes+(base+chunk)/8+half_id*4,sizeof(words));
#pragma unroll
            for (unsigned u=0; u<4; ++u) {
                unsigned c=chunk+16*u;
                unsigned own_word=words[(2*u+half_id)%4];
                unsigned peer_word=__builtin_amdgcn_permlanex16(
                    0,words[(2*u+1-half_id)%4],0x76543210U,0xfedcba98U,false,false);
                unsigned word=half_id==u/2 ? own_word : peer_word;
                Fragment a,b,lo;
#pragma unroll
                for (unsigned i=0; i<8; ++i) {
                    float w=(float((word>>(4*i))&15)+offset)*scale;
                    unsigned bits=scalar_float::f2u(w);
                    unsigned own=(bits+0x7fffU+((bits>>16)&1U))>>16;
                    unsigned other=__builtin_amdgcn_permlanex16(own,own,0x76543210U,0xfedcba98U,false,false);
                    b[i]=half_id ? other : own;
                    b[i+8]=half_id ? own : other;
                }
#pragma unroll
                for (unsigned m=0; m<Panels; ++m) {
                    unsigned row=first+m*16+lane%16;
                    const float* x=input+(p*k+c)*rows+(row<rows ? row : 0)*16;
                    __builtin_memcpy(&a,x,sizeof(a));
                    __builtin_memcpy(&lo,x+8,sizeof(lo));
                    sum[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,sum[m]);
                    sum[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo,b,sum[m]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned m=0; m<Panels; ++m) {
#pragma unroll
        for (unsigned i=0; i<8; ++i) {
            unsigned r=first+16*m+2*i+half_id;
            float result=sum[m][i];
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
    if (rows>=32) launch.template operator()<4>();
    else launch.template operator()<1>();
}
} // namespace strix::weight
