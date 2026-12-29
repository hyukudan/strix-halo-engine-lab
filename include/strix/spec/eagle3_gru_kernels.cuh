#pragma once

// Included by the backend headers after defining detail::Stream and sum.
#include "strix/spec/eagle3_gru_contract.hpp"

namespace strix::spec::eagle3_gru {
using Weights = WeightView<__half>;
static_assert(sizeof(__half) == 2 && sizeof(Weights) == 72);

inline bool bind(Weights& out, const void* host_header, const void* device_file,
                 std::size_t bytes) {
    return bind_view(out, host_header, device_file, bytes);
}

namespace detail {

template<int N>
static __global__ void rms(const float* x, const float* scale, float* y) {
    __shared__ float scratch[8];
    int t = threadIdx.x;
    float s = 0;
    for (int i = t; i < N; i += 256) s = fmaf(x[i], x[i], s);
    s = sum(s);
    if (!(t & 31)) scratch[t / 32] = s;
    __syncthreads();
    if (t < 32) {
        s = sum(t < 8 ? scratch[t] : 0.f);
        // torch.nn.RMSNorm defaults to epsilon of the input dtype (float).
        if (!t) scratch[0] = rsqrtf(s / N + 0x1p-23f);
    }
    __syncthreads();
    for (int i = t; i < N; i += 256) y[i] = x[i] * scratch[0] * scale[i];
}

struct alignas(16) Pack { __half v[8]; };

// Consecutive lanes read consecutive 16-byte chunks. Keep independent FP32
// accumulators to overlap conversion and FMA chains on the tied head.
template<int N, class T>
__device__ inline float dot(const __half* w, const T* x) {
    float a[8] = {};
    #pragma unroll 4
    for (int i = (threadIdx.x & 31) * 8; i < N; i += 256) {
        Pack p = *reinterpret_cast<const Pack*>(w + i);
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = fmaf(float(p.v[j]), float(x[i+j]), a[j]);
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1)
        for (int j = 0; j < d; ++j) a[j] += a[j+d];
    return sum(a[0]);
}

template<int N>
static __global__ void gemv(const __half* w, const float* x, float* y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float s = dot<N>(w + row * N, x);
    if (!(threadIdx.x & 31)) y[row] = s;
}

static __global__ void project(Weights w, Workspace* a, const int* token) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int r = row % (3 * width);
    bool input = row < 3 * width;
    float s = input ? dot<width>(w.wi + r * width, w.embedding + *token * width)
                    : dot<width>(w.wh + r * width, a->hidden);
    if (!(threadIdx.x & 31)) a->gates[row] = s + (input ? w.bi : w.bh)[r];
}

template<int W>
__device__ inline void update_hidden(float* hidden, const float* gates, const float* old) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* x = gates + i;
    const float* h = x + 3 * W;
    float r = 1.f / (1.f + expf(-(x[0] + h[0])));
    float z = 1.f / (1.f + expf(-(x[W] + h[W])));
    float n = tanhf(x[2 * W] + r * h[2 * W]);
    hidden[i] = n + z * (old[i] - n);
}

static __global__ void update(Workspace* a) {
    update_hidden<width>(a->hidden, a->gates, a->hidden);
}

__device__ inline Candidate best(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

template<bool Final>
static __global__ void argmax(Workspace* a, int* token) {
    __shared__ Candidate buf[256];
    int t = threadIdx.x, i = blockIdx.x * 256 + t;
    Candidate c;
    if constexpr (Final) {
        c = a->partial[t];
        for (int j = t + 256; j < vocab / 256; j += 256) c = best(c, a->partial[j]);
    } else {
        c = {a->logits[i], i};
    }
    buf[t] = c;
#if defined(__HIPCC__)
    // Preserve the block tree through stride 32. The first wave then owns
    // all remaining candidates, with the same lower-lane tie ordering.
    for (int d = 128; d >= 32; d >>= 1) {
        __syncthreads();
        if (t < d) buf[t] = best(buf[t], buf[t+d]);
    }
    __syncthreads();
    if (t < 32) {
        c = buf[t];
        for (int d = 16; d; d >>= 1) {
            Candidate other{__shfl_xor_sync(0xffffffffULL, c.score, d, 32),
                            __shfl_xor_sync(0xffffffffULL, c.id, d, 32)};
            c = best(c, other);
        }
        if (!t) buf[0] = c;
    }
#else
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (t < d) buf[t] = best(buf[t], buf[t+d]);
    }
#endif
    if (!t) {
        if constexpr (Final) *token = buf[0].id;
        else a->partial[blockIdx.x] = buf[0];
    }
}
} // namespace detail

// All pointers are device addresses. Enqueue only, check launch errors at the
// caller's stream/graph boundary. Input taps are contiguous FP32 [2,20,39] x 3072.
inline void fuse_3taps(Weights w, Workspace* a, const float* input, detail::Stream s) {
    detail::rms<taps><<<1,256,0,s>>>(input, w.pre, a->x);
    detail::gemv<taps><<<width / 4,128,0,s>>>(w.projection, a->x, a->hidden);
    detail::rms<width><<<1,256,0,s>>>(a->hidden, w.post, a->hidden);
}

// Caller supplies one valid device token in [0,vocab).
inline void gru_step(Weights w, Workspace* a, const int* input, detail::Stream s) {
    detail::project<<<6 * width / 4,128,0,s>>>(w, a, input);
    detail::update<<<width / 256,256,0,s>>>(a);
}

inline void rmsnorm_lm_head_argmax(Weights w, Workspace* a, int* output, detail::Stream s) {
    detail::rms<width><<<1,256,0,s>>>(a->hidden, w.norm, a->x);
    detail::gemv<width><<<vocab / 4,128,0,s>>>(w.embedding, a->x, a->logits);
    detail::argmax<false><<<vocab / 256,256,0,s>>>(a, output);
    detail::argmax<true><<<1,256,0,s>>>(a, output);
}

// Input and output may alias. For a chain pass ids+i and ids+i+1.
inline void draft_step(Weights w, Workspace* a, const int* input, int* output, detail::Stream s) {
    gru_step(w, a, input, s);
    rmsnorm_lm_head_argmax(w, a, output, s);
}

// All buffers, including both initial tokens, remain on device.
inline void draft_round(Weights w, Workspace* a, const float* taps_in, const int* prev_token,
                        const int* pending, int* ids, unsigned count, detail::Stream s) {
    detail::enqueue_round(prev_token, pending, ids, count,
        [&] { fuse_3taps(w, a, taps_in, s); },
        [&](const int* token) { gru_step(w, a, token, s); },
        [&](const int* token, int* out) { draft_step(w, a, token, out, s); });
}

} // namespace strix::spec::eagle3_gru
