#pragma once
#include "strix/weight/formats/packed_four_tile.hpp"
#include <cstddef>

namespace strix::exec::dense_step {
namespace fp = weight::scalar_float;
using fp::bf16_round;

__global__ void embedding(const unsigned* ids, const unsigned char* codes,
                          const void* scales, const __half* offsets, float global,
                          float* out, unsigned width) {
    unsigned j = blockIdx.x*256+threadIdx.x;
    std::size_t i = std::size_t{ids[blockIdx.y]}*width+j;
    unsigned q = weight::nibble(codes[i/2], static_cast<unsigned>(i & 1U));
    out[std::size_t{blockIdx.y}*width+j] = offsets ?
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
#elif defined(__HIPCC__)
    constexpr unsigned batch=4;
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
// Optional peaks buffer records per-row max(|out|) in the same pass.
__global__ void norm(const float* x, float* out, const unsigned short* weights,
                     unsigned width, float eps, bool centered, bool residual, float factor,
                     float* peaks = nullptr) {
    __shared__ float sum[256];
    unsigned t = threadIdx.x, base = blockIdx.x*width;
    float s = 0;
    visit_row(width,[&](unsigned j) { return x[base+j]; },
              [&](unsigned, float a) { s += a*a; });
    sum[t] = s;
    __syncthreads();
#if defined(STRIX_PACKED_ROWS_SM120)
    for (unsigned d=blockDim.x/2; d>=32; d/=2) {
        if (t<d) sum[t] += sum[t+d];
        __syncthreads();
    }
    if (t<32) {
        float v = sum[t];
        for (unsigned d=16; d; d/=2) v += __shfl_down_sync(0xffffffffU, v, d);
        if (!t) sum[0] = v;
    }
    __syncthreads();
#else
    for (unsigned d=blockDim.x/2; d; d/=2) {
        if (t<d) sum[t] += sum[t+d];
        __syncthreads();
    }
#endif
    float inv = 1.F/sqrtf(sum[0]/width+eps);
    float peak = 0.F;
    struct Inputs { float x, w, skip; };
    visit_row(width,[&](unsigned j) {
        float w = weights ? fp::u2f(unsigned(weights[j])<<16)+float(centered) : 1.F;
        return Inputs{x[base+j],w,residual?out[base+j]:0.F};
    },[&](unsigned j, Inputs a) {
        float y = bf16_round(a.x*inv*a.w);
        float v = residual ? bf16_round(a.skip+y) : bf16_round(y*factor);
        out[base+j] = v;
        if (peaks) peak = fmaxf(peak, fabsf(v));
    });
    if (peaks) {
        __syncthreads();
        sum[t] = peak;
        __syncthreads();
        for (unsigned d=blockDim.x/2; d; d/=2) {
            if (t<d) sum[t] = fmaxf(sum[t], sum[t+d]);
            __syncthreads();
        }
        if (!t) peaks[blockIdx.x] = sum[0];
    }
}

// Fused post-norm residual update + next pre-norm + per-row peak:
//   x[r] = bf16_round(x[r] + bf16_round(y[r] * inv1 * (w1 + 1)))
//   y[r] = bf16_round(x[r] * inv2 * (w2 + 1))
//   peaks[r] = max(|y[r]|)
// Bitwise identical to norm(post=true) + norm(post=false) + row_peaks.
__global__ void norm_residual_prenorm(float* y, float* x,
                                      const unsigned short* w_post,
                                      const unsigned short* w_pre,
                                      unsigned width, float eps_post, float eps_pre,
                                      float* peaks = nullptr) {
    __shared__ float smem[256];
    const unsigned t = threadIdx.x, base = blockIdx.x * width;
    float s1 = 0.F;
    visit_row(width, [&](unsigned j) { return y[base + j]; },
              [&](unsigned, float a) { s1 += a * a; });
    smem[t] = s1;
    __syncthreads();
#if defined(STRIX_PACKED_ROWS_SM120)
    for (unsigned d = blockDim.x / 2; d >= 32; d /= 2) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    if (t < 32) {
        float v = smem[t];
        for (unsigned d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffU, v, d);
        if (!t) smem[0] = v;
    }
    __syncthreads();
#else
    for (unsigned d = blockDim.x / 2; d; d /= 2) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
#endif
    const float inv1 = 1.F / sqrtf(smem[0] / width + eps_post);
    float s2 = 0.F;
    struct PostIn { float y, w, skip; };
    visit_row(width, [&](unsigned j) {
        return PostIn{y[base + j], fp::u2f(unsigned(w_post[j]) << 16) + 1.F, x[base + j]};
    }, [&](unsigned j, PostIn a) {
        float xn = bf16_round(a.skip + bf16_round(a.y * inv1 * a.w));
        x[base + j] = xn;
        s2 += xn * xn;
    });
    __syncthreads();
    smem[t] = s2;
    __syncthreads();
#if defined(STRIX_PACKED_ROWS_SM120)
    for (unsigned d = blockDim.x / 2; d >= 32; d /= 2) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    if (t < 32) {
        float v = smem[t];
        for (unsigned d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffU, v, d);
        if (!t) smem[0] = v;
    }
    __syncthreads();
#else
    for (unsigned d = blockDim.x / 2; d; d /= 2) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
#endif
    const float inv2 = 1.F / sqrtf(smem[0] / width + eps_pre);
    float peak = 0.F;
    struct PreIn { float x, w; };
    visit_row(width, [&](unsigned j) {
        return PreIn{x[base + j], fp::u2f(unsigned(w_pre[j]) << 16) + 1.F};
    }, [&](unsigned j, PreIn a) {
        float yn = bf16_round(a.x * inv2 * a.w);
        y[base + j] = yn;
        if (peaks) peak = fmaxf(peak, fabsf(yn));
    });
    if (peaks) {
        __syncthreads();
        smem[t] = peak;
        __syncthreads();
        for (unsigned d = blockDim.x / 2; d; d /= 2) {
            if (t < d) smem[t] = fmaxf(smem[t], smem[t + d]);
            __syncthreads();
        }
        if (!t) peaks[blockIdx.x] = smem[0];
    }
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

// Fused SwiGLU + per-row peak (1 CTA per row, float4 vectorized). Bitwise identical to swiglu + row_peak.
__global__ void swiglu_peak(float* gate, const float* up, float* peaks, unsigned width) {
    __shared__ float vals[256];
    const unsigned t = threadIdx.x;
    const unsigned vec_w = width / 4U;
    float4* gv = reinterpret_cast<float4*>(gate) + std::size_t{blockIdx.x} * vec_w;
    const float4* uv = reinterpret_cast<const float4*>(up) + std::size_t{blockIdx.x} * vec_w;
    float peak = 0.F;
    auto act = [](float g, float u) -> float {
        return bf16_round(g / (1.F + expf(-g)) * u);
    };
    for (unsigned j = t; j < vec_w; j += 256U) {
        const float4 g = gv[j], u = uv[j];
        const float4 out{act(g.x, u.x), act(g.y, u.y), act(g.z, u.z), act(g.w, u.w)};
        gv[j] = out;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w))));
    }
    vals[t] = peak;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) vals[t] = fmaxf(vals[t], vals[t + d]);
        __syncthreads();
    }
    if (!t) peaks[blockIdx.x] = vals[0];
    if (!blockIdx.x && t >= gridDim.x && t < 16U) peaks[t] = 0.F;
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
