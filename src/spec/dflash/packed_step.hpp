#pragma once
#include "spec/dflash/dflash_math.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/exec/gqa_step_device.hpp"

namespace strix::spec::dflash::packed {
using row_ops::decode_bf16;

// The physical row count is already clipped by the generation budget.
// Append the logical commit length to the reply, keeping proposals on device.
__global__ void verify_prefix(const unsigned* candidates, unsigned* result,
                              unsigned rows, const unsigned* stops) {
    result[rows]=static_cast<unsigned>(greedy_verified_row_count(rows-1,rows,
        spec::detail::GreedyRowSelections{candidates,result},DeviceWindowStops{stops+1,stops[0]}));
}

__global__ void linear(const std::uint16_t* matrix, const float* x, float* out, unsigned width) {
    unsigned lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    float sum=0;
    for (unsigned j=lane; j<width; j+=32)
        sum+=decode_bf16(matrix[row*width+j])*x[blockIdx.y*width+j];
    for (unsigned d=16; d; d/=2) sum+=exec::dense_step::shuffle(sum,d);
    if (!lane) out[blockIdx.y*gridDim.x*4+row]=sum;
}

__global__ void filter(row_ops::GroupedDeltaConvolution<std::uint16_t,true> conv, float* residual) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float y=conv.value(i/conv.width,i%conv.width);
    if (residual) residual[i]=row_ops::bf16_round(residual[i]+y);
    else conv.output[i]=y;
}

// Greedy selector. Each CTA owns a proposal row. Remove each winner from
// the temporary logits before the next reduction, breaking ties by token id.
__global__ void shortlist(float* logits, unsigned n, float multiplier, float cap,
                          unsigned* ids, float* unary) {
    unsigned t=threadIdx.x;
    __shared__ float scores[256];
    __shared__ unsigned index[256];
    logits+=(blockIdx.x+1)*n;
    for (unsigned j=t; j<n; j+=256) logits[j]=cap*tanhf(logits[j]*multiplier/cap);
    __syncthreads();
    for (unsigned k=0; k<16; ++k) {
        float best=-1e30F;
        unsigned id=0;
        for (unsigned j=t; j<n; j+=256)
            if (logits[j]>best) { best=logits[j]; id=j; }
        scores[t]=best;
        index[t]=id;
        __syncthreads();
        for (unsigned d=128; d; d/=2) {
            if (t<d && (scores[t+d]>scores[t] ||
                (scores[t+d]==scores[t] && index[t+d]<index[t]))) {
                scores[t]=scores[t+d];
                index[t]=index[t+d];
            }
            __syncthreads();
        }
        if (!t) {
            ids[blockIdx.x*16+k]=index[0];
            unary[blockIdx.x*16+k]=scores[0];
            logits[index[0]]=-1e30F;
        }
        __syncthreads();
    }
}

__global__ void select_path(const unsigned* ids, const float* unary, const float* hidden,
                            const std::uint16_t* pred, const std::uint16_t* succ,
                            unsigned* tokens) {
    unsigned c=threadIdx.x/32, lane=threadIdx.x%32;
    __shared__ float scores[16];
    for (unsigned r=0; r<15; ++r) {
        unsigned i=r*16+c;
        float sum=0;
        for (unsigned j=lane; j<256; j+=32)
            sum+=decode_bf16(pred[tokens[r]*256+j])*hidden[(r+1)*256+j]*decode_bf16(succ[ids[i]*256+j]);
        for (unsigned d=16; d; d/=2) sum+=exec::dense_step::shuffle(sum,d);
        if (!lane) scores[c]=sum+unary[i];
        __syncthreads();
        if (!threadIdx.x) {
            unsigned best=0;
            for (unsigned j=1; j<16; ++j) if (scores[j]>scores[best]) best=j;
            tokens[r+1]=ids[r*16+best];
        }
        __syncthreads();
    }
}
} // namespace strix::spec::dflash::packed
