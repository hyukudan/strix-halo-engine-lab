#pragma once
#include "strix/weight/formats/packed_four_tile.hpp"

namespace strix::weight {
// Pack one 16-element vector in place as two BF16 fragments. The
// scaled integer input can carry up to 18 significant bits. Round the
// residual to nearest even to retain the low bits as closely as possible.
__global__ void fractional_fragments(const float* x, float* packed) {
    unsigned base=(blockIdx.x*blockDim.x+threadIdx.x)*16;
    using Fragment = short __attribute__((ext_vector_type(16)));
    Fragment a,lo;
#pragma unroll
    for (unsigned i=0; i<16; ++i) {
        float value=x[base+i];
        unsigned hi=scalar_float::f2u(value)&0xffff0000U;
        a[i]=hi>>16;
        lo[i]=scalar_float::f2u(scalar_float::bf16_round(value-scalar_float::u2f(hi)))>>16;
    }
    __builtin_memcpy(packed+base,&a,sizeof(a));
    __builtin_memcpy(packed+base+8,&lo,sizeof(lo));
}

// Eight waves per 16 outputs. Each half decodes eight consecutive K
// elements and exchanges them to build the duplicated wave32 operands.
__global__ void fractional_wmma(const unsigned* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts, bool round) {
#if defined(__gfx1151__)
    using Fragment = short __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    const unsigned lane=threadIdx.x%32, half_id=lane/16;
    const unsigned col=blockIdx.x*16+lane%16;
    const unsigned n=gridDim.x*16, k=width/parts;
    const unsigned row=blockIdx.y*16+lane%16;
    // A masked output row may safely reuse row zero for the fragment.
    input+=(row<rows ? row : 0)*width;
    const unsigned wave=threadIdx.x/32;
    Acc sum{};
    for (unsigned p=0; p<parts; ++p) {
        const unsigned base=(p*n+col)*k;
#pragma clang loop unroll(disable)
        for (unsigned c=wave*16; c<k; c+=128) {
            unsigned group=(base+c)/256;
            float offset=__half2float(offsets[group]), scale=__half2float(scales[group]);
            unsigned word=codes[(base+c)/8+half_id];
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
            __builtin_memcpy(&a,input+p*k+c,sizeof(a));
            __builtin_memcpy(&lo,input+p*k+c+8,sizeof(lo));
            sum=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,sum);
            sum=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo,b,sum);
        }
    }
    __shared__ float partial[8][8][32];
#pragma unroll
    for (unsigned i=0; i<8; ++i) {
        partial[wave][i][lane]=sum[i];
    }
    __syncthreads();
    float result=0;
#pragma unroll
    for (unsigned j=0; j<8; ++j) result+=partial[j][wave][lane];
    unsigned r=blockIdx.y*16+2*wave+half_id;
    if (r<rows) output[r*n+col]=round ? scalar_float::bf16_round(result) : result;
#endif
}
} // namespace strix::weight
