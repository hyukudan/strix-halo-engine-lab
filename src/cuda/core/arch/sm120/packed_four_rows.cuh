#pragma once
#include "nvfp4_mma.cuh"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::cuda::core::nvfp4::sm120 {
// Warp computes 16 output channels by up to 8 activation rows. Keep the
// same K traversal and scale placement for single-token and verify graphs.
__global__ void packed_rows(const unsigned* weights, const unsigned* ws,
                            const unsigned* activations, const unsigned* as,
                            float* output, unsigned width, unsigned rows, float global) {
    unsigned lane=threadIdx.x%32, g=lane/4, t=lane%4;
    unsigned base=blockIdx.x*64+(threadIdx.x/32)*16;
    unsigned row=blockIdx.y*8+g;
    unsigned a=base+g, b=row<rows?row:0;
    float d[4]{};
    for (unsigned j=0; j<width/64; ++j) {
        auto w=weights+a*(width/8)+j*8+t;
        auto y=w+width;
        auto x=activations+b*(width/8)+j*8+t;
        unsigned sa=ws[(a+8*(lane%2))*(width/64)+j];
        unsigned sb=as[b*(width/64)+j];
        mma_detail::m16n8k64(d,w[0],y[0],w[4],y[4],x[0],x[4],sa,sb);
    }
#pragma unroll
    for (unsigned i=0; i<4; ++i) {
        unsigned r=blockIdx.y*8+t*2+i%2;
        if (r<rows) output[r*(gridDim.x*64)+a+8*(i/2)]=weight::scalar_float::bf16_round(d[i]*global);
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
