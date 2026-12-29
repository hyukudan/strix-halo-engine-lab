#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DFLASH_HD __host__ __device__ inline
#else
#define STRIX_DFLASH_HD inline
#endif

namespace strix::spec::dflash::gpu {
using std::size_t;

// Pass one worker per thread (index < count), or {} for serial host execution.
// Finish all workers before each dependent stage. Buffers are contiguous FP32
// and disjoint except for in-place RMSNorm and SiLU. Shapes come from DFlashView.
struct Worker {
    size_t index = 0;
    size_t count = 1;
};

STRIX_DFLASH_HD float dot(const float* x, const float* w, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += x[i] * w[i];
    return sum;
}

STRIX_DFLASH_HD void rmsnorm(const float* x, const float* weight, float* y,
                                 size_t rows, size_t d, Worker work = {}) {
    for (size_t i = work.index; i < rows; i += work.count) {
        const auto* row = x + i*d;
        const float inv = 1.f / sqrtf(dot(row, row, d) / static_cast<float>(d) + FLT_EPSILON);
        for (size_t j = 0; j < d; ++j) y[i*d+j] = row[j] * inv * weight[j];
    }
}

// X[rows,in] * W[out,in]^T, including single-row and residual projections.
STRIX_DFLASH_HD void linear(const float* x, const float* w, float* y,
                                size_t rows, size_t in, size_t out,
                                bool add = false, Worker work = {}) {
    for (size_t i = work.index; i < rows*out; i += work.count) {
        const float value = dot(x + (i/out)*in, w + (i%out)*in, in);
        if (add) y[i] += value;
        else y[i] = value;
    }
}

STRIX_DFLASH_HD void silu(float* x, size_t n, Worker work = {}) {
    for (size_t i = work.index; i < n; i += work.count)
        x[i] /= 1.f + expf(-x[i]);
}

// Q[K,d], KV[K+2,d] in target, anchor, learned mask-slot order.
// Every slot sees the complete snapshot, including later slots.
STRIX_DFLASH_HD bool attention(const float* q, const float* keys, const float* values,
                                   float* y, size_t k, size_t d, Worker work = {}) {
    constexpr size_t heads = 8;
    if ((k != 4 && k != 8) || !d || d % heads) return false;
    const size_t width = d / heads;
    for (size_t h = work.index; h < k*heads; h += work.count) {
        const size_t start = (h % heads)*width;
        float scores[10];
        float peak = -FLT_MAX;
        for (size_t j = 0; j < k+2; ++j) {
            scores[j] = dot(q + h*width, keys + j*d + start, width)
                        / sqrtf(static_cast<float>(width));
            if (scores[j] > peak) peak = scores[j];
        }
        float sum = 0;
        for (size_t j = 0; j < k+2; ++j) {
            scores[j] = expf(scores[j] - peak);
            sum += scores[j];
        }
        for (size_t a = 0; a < width; ++a) {
            float value = 0;
            for (size_t j = 0; j < k+2; ++j)
                value += scores[j] / sum * values[j*d + start + a];
            y[h*width + a] = value;
        }
    }
    return true;
}

struct Greedy {
    float best = -FLT_MAX;
    std::uint32_t winner = 0;

    STRIX_DFLASH_HD bool consider(float score, size_t j) {
        if (!(score >= -FLT_MAX && score <= FLT_MAX)) return false;
        if (score > best) {
            best = score;
            winner = static_cast<std::uint32_t>(j);
        }
        return true;
    }
};

STRIX_DFLASH_HD bool greedy_argmax(const float* logits, size_t vocab, std::uint32_t& id) {
    if (!vocab) return false;
    Greedy greedy{};
    for (size_t j = 0; j < vocab; ++j)
        if (!greedy.consider(logits[j], j)) return false;
    id = greedy.winner;
    return true;
}
// One normalized slot per call. Reuse up[d,rank] in reverse, then the
// embedding table. Caller supplies rank floats (unused for rank zero).
// Stream vocab scores so K concurrent slots need only K*rank scratch.
STRIX_DFLASH_HD bool output_head(const float* x, const float* up, const float* embedding,
                                     size_t d, size_t rank, size_t vocab, float* tmp,
                                     std::uint32_t& id) {
    if (rank) {
        for (size_t b = 0; b < rank; ++b) {
            float sum = 0;
            for (size_t a = 0; a < d; ++a) sum += x[a] * up[a*rank+b];
            tmp[b] = sum;
        }
        x = tmp;
    }
    const size_t r = rank ? rank : d;
    if (!vocab) return false;
    Greedy greedy{};
    for (size_t j = 0; j < vocab; ++j)
        if (!greedy.consider(dot(x, embedding + j*r, r), j)) return false;
    id = greedy.winner;
    return true;
}

#undef STRIX_DFLASH_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
static __global__ void normalize_rows(const float* x, const float* scale, float* y,
                                      size_t width, const unsigned* token = nullptr) {
    if (token) x += size_t(*token) * width;
    x += size_t(blockIdx.x) * width;
    y += size_t(blockIdx.x) * width;
    __shared__ float sums[256];
    const unsigned t = threadIdx.x;
    float s = 0;
    for (size_t i = t; i < width; i += 256) s = fmaf(x[i], x[i], s);
    sums[t] = s;
    for (unsigned stride = 128; stride; stride >>= 1) {
        __syncthreads();
        if (t < stride) sums[t] += sums[t + stride];
    }
    __syncthreads();
    const float inv = rsqrtf(sums[0] / float(width) + FLT_EPSILON);
    for (size_t i = t; i < width; i += 256) y[i] = x[i] * inv * scale[i];
}

static __global__ void init_slots(const float* src, float* slots, size_t count,
                                  const float* embedding, const unsigned* token, float* tmp, size_t rank) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) slots[i] = src[i];
    if (i < rank) tmp[i] = embedding[size_t(*token) * rank + i];
}

static __global__ void attend_k4(const float* q, const float* keys, const float* values, float* out, size_t d) {
    attention(q, keys, values, out, 4, d, {threadIdx.x, blockDim.x});
}

static __global__ void activate(float* ff, size_t n) {
    silu(ff, n, {blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x});
}
#endif
} // namespace strix::spec::dflash::gpu
