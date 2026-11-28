#pragma once

// Included in the integer projection launcher namespace.
// This binding preserves the FP64 scale and affine codebook identities.

using int2=int __attribute__((ext_vector_type(2)));
using int4=int __attribute__((ext_vector_type(4)));
using int8=int __attribute__((ext_vector_type(8)));
__device__ __constant__ int book[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
// One thread per actual row/group. Canonical sequential absmax and exact
// binary64 division; no cross-row statistics, reciprocal, fast math or atomics.
__global__ void prepare_kernel(const double* input,std::uint8_t* codes,double* scales,
    std::int32_t* sums,unsigned* error,std::uint32_t rows,std::uint32_t k,bool a4) {
    const std::uint64_t group=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(group>=static_cast<std::uint64_t>(rows)*(k/32U))return;
    const auto start=group*32U;
    double maximum=0;
    for(unsigned j=0;j<32;++j){const double x=input[start+j];
        if(!isfinite(x)){atomicOr(error,1U);return;}maximum=fmax(maximum,fabs(x));}
    const int qmax=a4?7:127;
    const double scale=maximum==0?1.0:maximum/static_cast<double>(qmax);
    if(!isfinite(scale)||scale<=0){atomicOr(error,2U);return;}
    int sum=0;
    for(unsigned j=0;j<32;++j) {
        const double x=input[start+j]/scale;
        const double lower=floor(x),fraction=x-lower;
        int q=static_cast<int>(lower);
        if(fraction>0.5||(fraction==0.5&&q%2!=0))++q;
        q=q>qmax?qmax:(q< -qmax?-qmax:q);
        codes[start+j]=static_cast<std::uint8_t>(static_cast<unsigned>(q)&(a4?15U:255U));sum+=q;
    }
    scales[group]=scale;sums[group]=sum;
}
template<bool Four,bool IQ,bool A4>
__global__ void project_kernel(const std::uint8_t* activations,const double* activation_scales,
    const std::int32_t* sums,const std::uint8_t* weights,const double* weight_scales,
    double* output,std::int32_t* integer_groups,unsigned* error,
    std::uint32_t rows,std::uint32_t columns,std::uint32_t k) {
    const unsigned lane=threadIdx.x; // exactly one Wave32 per workgroup
    const std::uint32_t input_row=blockIdx.y*16U+lane%16U;
    const std::uint32_t column=blockIdx.x*16U+lane%16U;
    const unsigned groups=k/32U;
    double result[8]={};
    for(unsigned g=0;g<groups;++g) {
        int8 accumulator{};
        for(unsigned panel=0;panel<2;++panel) {
            std::uint32_t aw[4]={},bw[4]={};
            constexpr unsigned bits=Four?4U:8U,per=32U/bits,mask=(1U<<bits)-1U;
            for(unsigned j=0;j<16;++j) {
                const auto kk=g*32U+panel*16U+j;
                int av=0,bv=0;
                if(input_row<rows) {
                    const unsigned code=activations[static_cast<std::uint64_t>(input_row)*k+kk];
                    if constexpr(A4)av=code<8U?static_cast<int>(code):static_cast<int>(code)-16;
                    else av=code<128U?static_cast<int>(code):static_cast<int>(code)-256;
                }
                if(column<columns) {
                    const auto packed=weights[(static_cast<std::uint64_t>(column)*groups+g)*16U+j];
                    const unsigned code=panel==0?packed&15U:packed>>4U;
                    if constexpr(IQ)bv=book[code];else bv=static_cast<int>(code);
                } // mask AFTER interpretation: IQ index zero is not padding.
                aw[j/per]|=(static_cast<unsigned>(av)&mask)<<((j%per)*bits);
                bw[j/per]|=(static_cast<unsigned>(bv)&mask)<<((j%per)*bits);
            }
            if constexpr(Four) {
                int2 a{},b{};for(unsigned v=0;v<2;++v){a[v]=__builtin_bit_cast(int,aw[v]);b[v]=__builtin_bit_cast(int,bw[v]);}
                accumulator=STRIX_HIP_WMMA_IU4(true,a,false,b,accumulator,false);
            } else {
                int4 a{},b{};for(unsigned v=0;v<4;++v){a[v]=__builtin_bit_cast(int,aw[v]);b[v]=__builtin_bit_cast(int,bw[v]);}
                accumulator=STRIX_HIP_WMMA_IU8(true,a,IQ,b,accumulator,false);
            }
        }
        // Accumulator VGPR v maps row 2*v+lane/16, column lane%16.
        // Every group is bounded by 32*127*127=516128. No saturation.
        for(unsigned v=0;v<8;++v) {
            const auto row=blockIdx.y*16U+2U*v+lane/16U;
            if(row>=rows||column>=columns)continue;
            std::int64_t corrected=accumulator[v];
            if constexpr(!IQ)corrected-=8LL*sums[static_cast<std::uint64_t>(row)*groups+g];
            if(corrected< -516128LL||corrected>516128LL){atomicOr(error,4U);continue;}
            const auto index=static_cast<std::uint64_t>(row)*columns+column;
            integer_groups[index*groups+g]=static_cast<std::int32_t>(corrected);
            const double scale=weight_scales[static_cast<std::uint64_t>(column)*groups+g]*
                activation_scales[static_cast<std::uint64_t>(row)*groups+g];
            result[v]+=scale*static_cast<double>(corrected);
            if(!isfinite(result[v]))atomicOr(error,8U);
        }
    }
    for(unsigned v=0;v<8;++v){const auto row=blockIdx.y*16U+2U*v+lane/16U;
        if(row<rows&&column<columns)output[static_cast<std::uint64_t>(row)*columns+column]=result[v];}
}
