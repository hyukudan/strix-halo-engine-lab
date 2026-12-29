#pragma once

#include <cmath>
#include <cstddef>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define STRIX_GDP_INLINE __device__ __forceinline__
#else
#define STRIX_GDP_INLINE inline
#endif

namespace strix::hip::core::gdp_direct {

struct Stage {
    float x[8][704]; // normalized Q, K[3], V[3]
    float retain[8], beta[8][3];
};

// Each physical lane owns four float4s spaced eight virtual lanes apart.
// Fold offsets 16 and 8 locally before the remaining XOR butterflies.
// CPU instantiation keeps all eight lanes together for the reference test.
template <int Lanes> struct Row {
    float s[Lanes][4][4];

    STRIX_GDP_INLINE float dot(const float *x, int lane) const {
        float sum[Lanes];
        for (int i = 0; i < Lanes; ++i) {
            float p[4];
            for (int j = 0; j < 4; ++j) {
                const float *k = x + (lane + i + 8 * j) * 4;
                const float *a = s[i][j];
                p[j] = fmaf(k[0], a[0], fmaf(k[1], a[1], fmaf(k[2], a[2], k[3] * a[3])));
            }
            sum[i] = (p[0] + p[2]) + (p[1] + p[3]);
        }
#ifdef __HIPCC__
        static_assert(Lanes == 1);
        for (int d = 4; d; d >>= 1) sum[0] += __shfl_xor(sum[0], d, 8);
#else
        static_assert(Lanes == 8);
        for (int d = 4; d; d >>= 1)
            for (int i = 0; i < d; ++i) sum[i] += sum[i + d];
#endif
        return sum[0];
    }

    STRIX_GDP_INLINE float step(const Stage &stage, int t, int v, int lane) {
        const float *x = stage.x[t];
        for (auto &part : s)
            for (auto &quad : part)
                for (float &a : quad) a *= stage.retain[t];
        for (int r = 0; r < 3; ++r) {
            const float *k = x + 128 * (1 + r);
            const float delta = (x[512 + r * 64 + v] - dot(k, lane)) * stage.beta[t][r];
            for (int i = 0; i < Lanes; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 4; ++c) {
                        float &a = s[i][j][c];
                        a = fmaf(k[(lane + i + 8 * j) * 4 + c], delta, a);
                    }
        }
        return dot(x, lane);
    }
};

// 44 coalesced stripes per thread. Keep the next stage in registers while
// consuming LDS. Inactive tail rows are neither fetched nor consumed.
struct Pending {
    float stripe[44];
    float scalar;

    STRIX_GDP_INLINE void fetch(const float *x, const float *beta, const float *retain, unsigned first,
                                unsigned count, unsigned tid, unsigned heads, unsigned head) {
#ifdef __HIPCC__
#pragma unroll
#endif
        for (unsigned j = 0; j < 44; ++j) {
            const unsigned idx = j * 128 + tid;
            const unsigned t = idx / 704;
            const auto row = std::size_t(first + t) * heads + head;
            stripe[j] = t < count ? x[row * 704 + idx % 704] : 0.f;
        }
        const auto row = std::size_t(first + tid / 4) * heads + head;
        scalar = tid / 4 >= count ? 0.f : (tid % 4 == 3 ? retain[row] : beta[row * 3 + tid % 4]);
    }

    STRIX_GDP_INLINE void publish(Stage &stage, unsigned tid) const {
#ifdef __HIPCC__
#pragma unroll
#endif
        for (unsigned j = 0; j < 44; ++j) {
            const unsigned idx = j * 128 + tid;
            stage.x[idx / 704][idx % 704] = stripe[j];
        }
        if (tid < 32) {
            if (tid % 4 == 3)
                stage.retain[tid / 4] = scalar;
            else
                stage.beta[tid / 4][tid % 4] = scalar;
        }
    }
};

#ifdef __HIPCC__
static __global__ __launch_bounds__(128) void prefill(float *__restrict__ memory, const float *__restrict__ x,
                                                      const float *__restrict__ beta,
                                                      const float *__restrict__ retain,
                                                      const float *__restrict__ gate, float *__restrict__ raw,
                                                      unsigned tokens) {
    __shared__ Stage stage;
    const int lane = int(threadIdx.x % 8);
    const int v = int(blockIdx.y * 32 + threadIdx.x / 8);
    float *base = memory + (blockIdx.x * 64 + unsigned(v)) * 128 + lane * 4;
    Row<1> rows[2];
#pragma unroll
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c) rows[b].s[0][j][c] = base[b * 16 * 128 + j * 32 + c];

    Pending next;
    next.fetch(x, beta, retain, 0, min(tokens, 8U), threadIdx.x, gridDim.x, blockIdx.x);
    for (unsigned first = 0; first < tokens; first += 8) {
        if (first)
            __syncthreads();
        next.publish(stage, threadIdx.x);
        __syncthreads();
        const unsigned left = tokens - first;
        if (left > 8)
            next.fetch(x, beta, retain, first + 8, min(left - 8, 8U), threadIdx.x, gridDim.x, blockIdx.x);
#pragma unroll 1
        for (int t = 0; t < int(min(left, 8U)); ++t) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int value = v + 16 * b;
                const float y = rows[b].step(stage, t, value, lane);
                if (!lane) {
                    const auto idx =
                        (std::size_t(first + unsigned(t)) * gridDim.x + blockIdx.x) * 64 + unsigned(value);
                    const float g = gate[idx];
                    raw[idx] = y * (1.f / sqrtf(128.f)) * (g / (1.f + __expf(-g)));
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c) base[b * 16 * 128 + j * 32 + c] = rows[b].s[0][j][c];
}
#endif
} // namespace strix::hip::core::gdp_direct
#undef STRIX_GDP_INLINE
