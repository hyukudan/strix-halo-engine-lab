#pragma once

#include "strix/spec/eagle3_gru_draft_cuda.cuh"
#include <cfloat>
#include <type_traits>

// K4 block proposals with two context rows, eight heads and FP32 accumulation.
// Normalization and attention use one warp per row and per slot/head respectively.
namespace strix::spec::dflash_cuda {
namespace gr = strix::spec::eagle3_gru;

static __global__ void normalize(const float* x, const float* scale, float* y, unsigned n) {
    const unsigned lane = threadIdx.x;
    x += blockIdx.x * n;
    y += blockIdx.x * n;
    float s = 0;
    for (unsigned i = lane; i < n; i += 32) s = fmaf(x[i], x[i], s);
    s = gr::detail::sum(s);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, s, 0) / float(n) + FLT_EPSILON);
    for (unsigned i = lane; i < n; i += 32) y[i] = x[i] * inv * scale[i];
}

// One warp per output channel. Reuse each weight across the short batch.
template<int Rows, class Output>
static __global__ void project(const float* x, const float* w, Output* y, unsigned n,
                               unsigned out, bool add, const unsigned* token) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= out) return;
    if (token) x += size_t(*token) * n;
    w += size_t(row) * n;
    float acc[Rows]{};
    for (unsigned i = threadIdx.x % 32; i < n; i += 32) {
        const float a = w[i];
        #pragma unroll
        for (int j = 0; j < Rows; ++j) acc[j] = fmaf(a, x[j*n+i], acc[j]);
    }
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        float s = gr::detail::sum(acc[j]);
        if (!(threadIdx.x % 32)) {
            if constexpr (std::is_same_v<Output, gr::Workspace>) y[j].logits[row] = s;
            else y[j*out+row] = add ? y[j*out+row] + s : s;
        }
    }
}

static __global__ void attend(const float* q, const float* keys, const float* values,
                              float* y, unsigned d) {
    const unsigned h = blockIdx.x, width = d / 8, lane = threadIdx.x;
    const unsigned start = (h % 8) * width;
    float score[6], peak = -FLT_MAX, total = 0;
    for (unsigned j = 0; j < 6; ++j) {
        float s = 0;
        for (unsigned i = lane; i < width; i += 32)
            s = fmaf(q[h*width+i], keys[j*d+start+i], s);
        s = gr::detail::sum(s);
        score[j] = __shfl_sync(0xffffffff, s, 0) / sqrtf(float(width));
        peak = fmaxf(peak, score[j]);
    }
    for (float& s : score) total += (s = expf(s - peak));
    for (unsigned i = lane; i < width; i += 32) {
        float s = 0;
        for (unsigned j = 0; j < 6; ++j) s += score[j] / total * values[j*d+start+i];
        y[h*width+i] = s;
    }
}

static __global__ void activate(float* x, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] /= 1.f + expf(-x[i]);
}

static __global__ void gather(const float* table, const unsigned* token, float* y, unsigned d) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i < d) y[i] = table[size_t(*token)*d+i];
}

} // namespace strix::spec::dflash_cuda
