#pragma once
#include "strix/weight/formats/packed_four_tile.hpp"

namespace strix::exec::dense_step {
namespace fp = weight::scalar_float;
using fp::bf16_round;

__global__ void embedding(const unsigned* ids, const unsigned char* codes,
                          const void* scales, const __half* offsets, float global,
                          float* out, unsigned width) {
    unsigned j = blockIdx.x*256+threadIdx.x;
    unsigned i = ids[blockIdx.y]*width+j;
    unsigned q = weight::nibble(codes[i/2],i);
    out[blockIdx.y*width+j] = offsets ?
        weight::fractional_q4(q,__half2float(offsets[i/256]),
            __half2float(static_cast<const __half*>(scales)[i/256])) :
        bf16_round(weight::nvfp4_weight(q,static_cast<const unsigned char*>(scales)[i/16],global));
}

// Load a strip before consuming it. This exposes independent memory
// requests even for in-place operations. Preserve each thread's visit order.
template<class Read, class Apply>
__device__ inline void visit_row(unsigned width, Read read, Apply apply) {
    unsigned j=threadIdx.x;
#if defined(STRIX_PACKED_ROWS_SM120)
    constexpr unsigned batch=8;
    for (; j+(batch-1)*blockDim.x<width; j+=batch*blockDim.x) {
        decltype(read(j)) values[batch];
#pragma unroll
        for (unsigned i=0;i<batch;++i) values[i]=read(j+i*blockDim.x);
#pragma unroll
        for (unsigned i=0;i<batch;++i) apply(j+i*blockDim.x,values[i]);
    }
#endif
    for (; j<width; j+=blockDim.x) apply(j,read(j));
}

// One CTA per row. With a residual, accumulate into the output in place.
__global__ void norm(const float* x, float* out, const unsigned short* weights,
                     unsigned width, float eps, bool centered, bool residual, float factor) {
    __shared__ float sum[256];
    unsigned t = threadIdx.x, base = blockIdx.x*width;
    float s = 0;
    visit_row(width,[&](unsigned j) { return x[base+j]; },
              [&](unsigned, float a) { s += a*a; });
    sum[t] = s;
    __syncthreads();
    for (unsigned d=blockDim.x/2; d; d/=2) {
        if (t<d) sum[t] += sum[t+d];
        __syncthreads();
    }
    float inv = 1.F/sqrtf(sum[0]/width+eps);
    struct Inputs { float x, w, skip; };
    visit_row(width,[&](unsigned j) {
        float w = weights ? fp::u2f(unsigned(weights[j])<<16)+float(centered) : 1.F;
        return Inputs{x[base+j],w,residual?out[base+j]:0.F};
    },[&](unsigned j, Inputs a) {
        float y = bf16_round(a.x*inv*a.w);
        out[base+j] = residual ? bf16_round(a.skip+y) : bf16_round(y*factor);
    });
}

__global__ void quantize(const float* x, float* out, unsigned width, float global,
                          unsigned char* packed=nullptr, unsigned char* scales=nullptr,
                          const float* remote=nullptr) {
    __shared__ float peaks[256];
    unsigned t = threadIdx.x, base = blockIdx.x*width;
    float peak = 0;
    auto read=[&](unsigned j) { return x[base+j]; };
    visit_row(width,read,[&](unsigned, float v) { peak = fmaxf(peak,fabsf(v)); });
    peaks[t] = peak;
    __syncthreads();
    for (unsigned d=blockDim.x/2; d; d/=2) {
        if (t<d) peaks[t] = fmaxf(peaks[t],peaks[t+d]);
        __syncthreads();
    }
    if (global>0) {
        auto code=fp::e4m3_encode(fminf(448.F,fmaxf(peaks[0]/(6*global),0x1p-9F)));
        float scale=global*fp::e4m3(code);
        if (packed) {
            if (!t) scales[blockIdx.x]=code;
            if (t<8) packed[base/2+t]=fp::e2m1_encode_scaled(x[base+2*t],scale) |
                (fp::e2m1_encode_scaled(x[base+2*t+1],scale)<<4);
        } else out[base+t] = fp::e2m1(fp::e2m1_encode_scaled(x[base+t],scale))*scale;
    } else {
        float maximum=remote?fmaxf(peaks[0],remote[blockIdx.x]):peaks[0];
        float scale = __half2float(__float2half(fmaxf(maximum/127.F,0x1p-24F)));
        visit_row(width,read,[&](unsigned j, float v) {
            out[base+j] = scale*fminf(127.F,fmaxf(-127.F,nearbyintf(v/scale)));
        });
    }
}

__global__ void swiglu(float* gate, const float* up) {
    unsigned i = blockIdx.x*256+threadIdx.x;
    gate[i] = bf16_round(gate[i]/(1.F+expf(-gate[i]))*up[i]);
}

__global__ void capped_argmax(const float* logits, unsigned n, float multiplier,
                              float cap, unsigned* ids) {
    __shared__ float scores[256];
    __shared__ unsigned indices[256];
    unsigned t = threadIdx.x, best = n;
    float score = -1e30F;
    for (unsigned j=t; j<n; j+=256) {
        float a = cap*tanhf(logits[blockIdx.x*n+j]*multiplier/cap);
        if (a>score) { score=a; best=j; }
    }
    scores[t]=score;
    indices[t]=best;
    __syncthreads();
    for (unsigned d=128; d; d/=2) {
        if (t<d && (scores[t+d]>scores[t] ||
            (scores[t+d]==scores[t] && indices[t+d]<indices[t]))) {
            scores[t]=scores[t+d];
            indices[t]=indices[t+d];
        }
        __syncthreads();
    }
    if (!t) ids[blockIdx.x]=indices[0];
}
} // namespace strix::exec::dense_step
