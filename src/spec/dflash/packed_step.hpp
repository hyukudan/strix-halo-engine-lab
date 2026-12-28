#pragma once
#include "spec/dflash/dflash_rows.hpp"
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

__global__ void verify_prefix_batched(const unsigned* candidates, const unsigned* result,
                                      const unsigned* row_offsets, const unsigned* row_counts,
                                      unsigned* kept_out, const unsigned* stops) {
    const unsigned b=blockIdx.x;
    const unsigned off=row_offsets[b];
    const unsigned rows=row_counts[b];
    kept_out[b]=static_cast<unsigned>(greedy_verified_row_count(rows-1,rows,
        spec::detail::GreedyRowSelections{candidates+off+1,result+off},
        DeviceWindowStops{stops+1,stops[0]}));
}

template<unsigned Rows=1>
__global__ void linear(const std::uint16_t* matrix, const float* x, float* out, unsigned width) {
    unsigned lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    float sum[Rows]{};
    for (unsigned j=lane; j<width; j+=32) {
        float w=decode_bf16(matrix[row*width+j]);
#pragma unroll
        for (unsigned r=0; r<Rows; ++r)
            sum[r]+=w*x[(blockIdx.y*Rows+r)*width+j];
    }
#pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        for (unsigned d=16; d; d/=2) sum[r]+=exec::dense_step::shuffle(sum[r],d);
        if (!lane) out[(blockIdx.y*Rows+r)*gridDim.x*4+row]=sum[r];
    }
}

__global__ void filter(row_ops::GroupedDeltaConvolution<std::uint16_t,true> conv, float* residual) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float y=conv.value(i/conv.width,i%conv.width);
    if (residual) residual[i]=row_ops::bf16_round(residual[i]+y);
    else conv.output[i]=y;
}

__global__ void filter_batched(row_ops::GroupedDeltaConvolution<std::uint16_t,true> conv,
                               unsigned block_rows, unsigned delta_width, float* residual) {
    const unsigned b=blockIdx.y;
    const std::size_t row_stride=std::size_t{block_rows}*conv.width;
    conv.input+=b*row_stride;
    conv.delta+=std::size_t{b}*block_rows*delta_width;
    conv.output+=b*row_stride;
    unsigned i=blockIdx.x*256+threadIdx.x;
    float y=conv.value(i/conv.width,i%conv.width);
    if (residual) residual[b*row_stride+i]=row_ops::bf16_round(residual[b*row_stride+i]+y);
    else conv.output[i]=y;
}

// Contiguous chunks keep local winner indices ordered by vocabulary
// range. Merge the 16 winners per chunk with the same tie rule.
inline constexpr unsigned chunks=64;
// Each CTA owns a row or chunk. Break score ties by original token id.
template<bool Merge=false>
__global__ void shortlist(float* logits, unsigned n, float multiplier, float cap,
                          unsigned* ids, float* unary, const unsigned* source=nullptr, unsigned* failure=nullptr,
                          unsigned id_offset=0) {
    if (failure && !blockIdx.x && !blockIdx.y && !threadIdx.x) *failure=0;
    unsigned t=threadIdx.x;
    __shared__ float scores[256];
    __shared__ unsigned index[256];
    unsigned base=0;
    if constexpr (Merge) {
        logits+=blockIdx.x*n;
        source+=blockIdx.x*n;
    } else {
        base=n*blockIdx.y/gridDim.y;
        logits+=(blockIdx.x+1)*n+base;
        n=n*(blockIdx.y+1)/gridDim.y-base;
    }
    auto token=[&](unsigned j) { return Merge ? source[j] : id_offset+base+j; };
    if constexpr (!Merge) {
        if (cap > 0.F || multiplier != 1.F) {
            for (unsigned j=t; j<n; j+=256) {
                const float scaled=logits[j]*multiplier;
                logits[j]=cap > 0.F ? cap*tanhf(scaled/cap) : scaled;
            }
        }
    }
    __syncthreads();
    for (unsigned k=0; k<16; ++k) {
        float best=-1e30F;
        unsigned id=0;
        for (unsigned j=t; j<n; j+=256)
            if (logits[j]>best || (Merge && logits[j]==best && token(j)<token(id))) { best=logits[j]; id=j; }
        scores[t]=best;
        index[t]=id;
        __syncthreads();
        for (unsigned d=128; d; d/=2) {
            if (t<d && (scores[t+d]>scores[t] ||
                (scores[t+d]==scores[t] && token(index[t+d])<token(index[t])))) {
                scores[t]=scores[t+d];
                index[t]=index[t+d];
            }
            __syncthreads();
        }
        if (!t) {
            unsigned dst=(blockIdx.x*gridDim.y+blockIdx.y)*16+k;
            ids[dst]=token(index[0]);
            unary[dst]=scores[0];
            logits[index[0]]=-1e30F;
        }
        __syncthreads();
    }
}

// Batched first-stage shortlist over C blocks of block_rows rows each.
// When Compact=false (default), skips row 0 (anchor) of every block.
// When Compact=true, logits holds only the C * block_rows draft rows contiguously.
// Merge stage reuses shortlist<true> directly.
template<bool Compact=false>
__global__ void shortlist_batched(float* logits, unsigned n, float multiplier, float cap,
                                  unsigned* ids, float* unary, unsigned block_rows,
                                  unsigned* failure=nullptr, unsigned id_offset=0) {
    if (failure && !blockIdx.x && !blockIdx.y && !threadIdx.x) *failure=0;
    std::size_t logit_row=blockIdx.x;
    if constexpr (!Compact) {
        const unsigned draft_rows=block_rows-1;
        const unsigned b=blockIdx.x/draft_rows;
        const unsigned r=blockIdx.x%draft_rows;
        logit_row=std::size_t{b}*block_rows+r+1;
    }
    unsigned t=threadIdx.x;
    __shared__ float scores[256];
    __shared__ unsigned index[256];
    unsigned base=n*blockIdx.y/gridDim.y;
    logits+=logit_row*n+base;
    n=n*(blockIdx.y+1)/gridDim.y-base;
    auto token=[&](unsigned j) { return id_offset+base+j; };
    if (cap > 0.F || multiplier != 1.F) {
        for (unsigned j=t; j<n; j+=256) {
            const float scaled=logits[j]*multiplier;
            logits[j]=cap > 0.F ? cap*tanhf(scaled/cap) : scaled;
        }
    }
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
                (scores[t+d]==scores[t] && token(index[t+d])<token(index[t])))) {
                scores[t]=scores[t+d];
                index[t]=index[t+d];
            }
            __syncthreads();
        }
        if (!t) {
            unsigned dst=(blockIdx.x*gridDim.y+blockIdx.y)*16+k;
            ids[dst]=token(index[0]);
            unary[dst]=scores[0];
            logits[index[0]]=-1e30F;
        }
        __syncthreads();
    }
}

// Only the address of the anchor is stable across graph replays.
struct ResidentEdges {
    row_ops::EdgeScores edges;
    const unsigned* anchor;
    __host__ __device__ void operator()(std::size_t i) const {
        auto current=edges;
        current.anchor=*anchor;
        current(i);
    }
};

__global__ void select_path(const unsigned* ids, const float* unary, const float* hidden,
                            const std::uint16_t* pred, const std::uint16_t* succ,
                            unsigned* tokens, unsigned steps=15) {
    unsigned c=threadIdx.x/32, lane=threadIdx.x%32;
    __shared__ float scores[16];
    __shared__ unsigned cur_tok;
    if (!threadIdx.x) cur_tok=tokens[0];
    __syncthreads();
    for (unsigned r=0; r<steps; ++r) {
        unsigned i=r*16+c;
        float sum=0;
        for (unsigned j=lane; j<256; j+=32)
            sum+=decode_bf16(pred[cur_tok*256+j])*hidden[(r+1)*256+j]*decode_bf16(succ[ids[i]*256+j]);
        for (unsigned d=16; d; d/=2) sum+=exec::dense_step::shuffle(sum,d);
        if (!lane) scores[c]=sum+unary[i];
        __syncthreads();
        if (!threadIdx.x) {
            unsigned best=0;
            for (unsigned j=1; j<16; ++j) if (scores[j]>scores[best]) best=j;
            cur_tok=ids[r*16+best];
            tokens[r+1]=cur_tok;
        }
        __syncthreads();
    }
}

__global__ void select_path_batched(const unsigned* ids, const float* unary, const float* hidden,
                                    const std::uint16_t* pred, const std::uint16_t* succ,
                                    unsigned* tokens, unsigned steps=15, unsigned block_rows=16) {
    const unsigned b=blockIdx.x;
    ids+=std::size_t{b}*steps*16;
    unary+=std::size_t{b}*steps*16;
    hidden+=std::size_t{b}*block_rows*256;
    tokens+=std::size_t{b}*block_rows;
    unsigned c=threadIdx.x/32, lane=threadIdx.x%32;
    __shared__ float scores[16];
    __shared__ unsigned cur_tok;
    if (!threadIdx.x) cur_tok=tokens[0];
    __syncthreads();
    for (unsigned r=0; r<steps; ++r) {
        unsigned i=r*16+c;
        float sum=0;
        for (unsigned j=lane; j<256; j+=32)
            sum+=decode_bf16(pred[cur_tok*256+j])*hidden[(r+1)*256+j]*decode_bf16(succ[ids[i]*256+j]);
        for (unsigned d=16; d; d/=2) sum+=exec::dense_step::shuffle(sum,d);
        if (!lane) scores[c]=sum+unary[i];
        __syncthreads();
        if (!threadIdx.x) {
            unsigned best=0;
            for (unsigned j=1; j<16; ++j) if (scores[j]>scores[best]) best=j;
            cur_tok=ids[r*16+best];
            tokens[r+1]=cur_tok;
        }
        __syncthreads();
    }
}
} // namespace strix::spec::dflash::packed
