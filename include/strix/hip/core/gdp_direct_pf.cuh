#pragma once

#include <cmath>
#include <cstddef>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include "strix/hip_wave32_dpp.hpp"
#define STRIX_GDP_INLINE __device__ __forceinline__
#else
#define STRIX_GDP_INLINE inline
#endif

namespace strix::hip::core::gdp_direct {

// A wave moves one or two tokens in 128-float stripes. Eight adjacent quads
// span 32 LDS words. Repeated subgroups read the same addresses.
struct alignas(16) Quad {
    float x[4];
};

STRIX_GDP_INLINE Quad load_quad(const float *p) {
    Quad q;
#ifdef __HIPCC__
    __builtin_memcpy(&q, __builtin_assume_aligned(p, 16), sizeof(q));
#else
    for (int i = 0; i < 4; ++i) q.x[i] = p[i];
#endif
    return q;
}

// Widen four packed xconv elements before staging. Gate and state stay FP32.
template <class X> STRIX_GDP_INLINE Quad load_quad(const X *p) {
    static_assert(sizeof(X) == 2);
    alignas(8) X packed[4];
#ifdef __HIPCC__
    __builtin_memcpy(packed, __builtin_assume_aligned(p, 8), sizeof(packed));
#else
    for (int i = 0; i < 4; ++i) packed[i] = p[i];
#endif
    Quad q;
    for (int i = 0; i < 4; ++i) q.x[i] = static_cast<float>(packed[i]);
    return q;
}

template <int Values> struct Tile {
    Quad qk[8][4][4][8]; // token, Q/K, stripe, subgroup lane
    Quad value[8][4][Values / 4]; // V0..2 and output gate
    Quad coef[8]; // sigmoid beta[3], retain
};

#ifndef __HIPCC__
using Stage = Tile<64>; // full-head serial reference
#endif

// Each physical lane owns four float4s spaced eight virtual lanes apart.
// Fold offsets 16 and 8 locally before the remaining XOR butterflies.
// CPU instantiation keeps all eight lanes together for the reference test.
template <int Lanes> struct Row {
    float s[Lanes][4][4];

    STRIX_GDP_INLINE float dot(const Quad (&x)[4][8], int lane) const {
        float sum[Lanes];
        for (int i = 0; i < Lanes; ++i) {
            float p[4];
            for (int j = 0; j < 4; ++j) {
                const float *k = x[j][lane + i].x;
                const float *a = s[i][j];
                p[j] = fmaf(k[0], a[0], fmaf(k[1], a[1], fmaf(k[2], a[2], k[3] * a[3])));
            }
            sum[i] = (p[0] + p[2]) + (p[1] + p[3]);
        }
#ifdef __HIPCC__
        static_assert(Lanes == 1);
        // Only the low three lane bits change, so xor32 stays within each
        // eight-lane group. Preserve the FP32 butterfly order on every lane.
        using hip_wave32_dpp::DppExchange;
        using hip_wave32_dpp::xor32;
        sum[0] += xor32<4, DppExchange>(sum[0]);
        sum[0] += xor32<2, DppExchange>(sum[0]);
        sum[0] += xor32<1, DppExchange>(sum[0]);
#else
        static_assert(Lanes == 8);
        for (int d = 4; d; d >>= 1)
            for (int i = 0; i < d; ++i) sum[i] += sum[i + d];
#endif
        return sum[0];
    }

    template <int Values, int N>
    STRIX_GDP_INLINE static void advance(Row (&rows)[N], const Tile<Values> &stage, int t,
                                         int v, int lane, float (&out)[N]) {
        const auto &x = stage.qk[t];
        const auto &coef = stage.coef[t].x;
        for (auto &row : rows)
            for (auto &part : row.s)
                for (auto &quad : part)
                    for (float &a : quad) a *= coef[3];
        for (int r = 0; r < 3; ++r) {
            const auto &k = x[r + 1];
            float delta[N];
            for (int b = 0; b < N; ++b) {
                const float val = stage.value[t][r][(v + b) / 4].x[(v + b) % 4];
                delta[b] = (val - rows[b].dot(k, lane)) * coef[r];
            }
            for (int i = 0; i < Lanes; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 4; ++c)
                        for (int b = 0; b < N; ++b) {
                            float &a = rows[b].s[i][j][c];
                            a = fmaf(k[j][lane + i].x[c], delta[b], a);
                        }
        }
        for (int b = 0; b < N; ++b) out[b] = rows[b].dot(x[0], lane);
    }

#ifndef __HIPCC__
    float step(const Stage &stage, int t, int v, int lane) {
        Row rows[1] = {*this};
        float out[1];
        advance(rows, stage, t, v, lane, out);
        *this = rows[0];
        return out[0];
    }
#endif
};

// Two V rows per eight-lane subgroup in both launch shapes.
template <int Values, unsigned Threads = 128> struct Prefetch {
    static_assert((Values == 32 || Values == 64) && (Threads == 128 || Threads == 256));
    static constexpr unsigned stripes = 256 / Threads;
    static constexpr unsigned values = 8 * Values / Threads;
    Quad qk[stripes][4], value[values], coef;

    template <class X = float>
    STRIX_GDP_INLINE void fetch(const X *x, const float *beta, const float *retain, unsigned first,
                                unsigned count, unsigned tid, unsigned heads, unsigned head,
                                unsigned offset = 0, const float *gate = nullptr) {
        // Clamp the last partial tile to live rows. Only count rows execute.
        for (unsigned d = 0; d < stripes; ++d) {
            const unsigned t = tid / 32 * stripes + d;
            const auto row = std::size_t(first + (t < count ? t : count - 1)) * heads + head;
            for (unsigned a = 0; a < 4; ++a)
                qk[d][a] = load_quad(x + row * 704 + a * 128 + tid % 32 * 4);
        }
        for (unsigned j = 0; j < values; ++j) {
            const unsigned i = tid + j * Threads;
            const unsigned t = i / Values, a = i % Values / (Values / 4);
            const auto row = std::size_t(first + (t < count ? t : count - 1)) * heads + head;
            const unsigned col = offset + i % (Values / 4) * 4;
            if (a < 3)
                value[j] = load_quad(x + row * 704 + 512 + a * 64 + col);
            else
                value[j] = gate ? load_quad(gate + row * 64 + col) : Quad{};
        }
        if (tid < 8) {
            const auto row = std::size_t(first + (tid < count ? tid : count - 1)) * heads + head;
            coef = {{beta[row * 3], beta[row * 3 + 1], beta[row * 3 + 2], retain[row]}};
        }
    }

    STRIX_GDP_INLINE void publish(Tile<Values> &stage, unsigned tid) const {
        for (unsigned d = 0; d < stripes; ++d)
            for (unsigned a = 0; a < 4; ++a)
                stage.qk[tid / 32 * stripes + d][a][tid % 32 / 8][tid % 8] = qk[d][a];
        for (unsigned j = 0; j < values; ++j) {
            const unsigned i = tid + j * Threads;
            stage.value[i / Values][i % Values / (Values / 4)][i % (Values / 4)] = value[j];
        }
        if (tid < 8) stage.coef[tid] = coef;
    }
};

#ifndef __HIPCC__
using Pending = Prefetch<64>;
#else
template <int Values, class X = float>
static __global__ __launch_bounds__(Values * 4) void prefill(float *__restrict__ memory, const X *__restrict__ x,
                                                      const float *__restrict__ beta,
                                                      const float *__restrict__ retain,
                                                      const float *__restrict__ gate, float *__restrict__ raw,
                                                      unsigned tokens) {
    if (!tokens) return;
    using Stage = Tile<Values>;
    __shared__ Stage stages[2];
    const unsigned tid = threadIdx.x, offset = blockIdx.y * Values;
    const int lane = int(tid % 8), v = int(tid / 8) * 2;
    float *base = memory + (blockIdx.x * 64 + offset + unsigned(v)) * 128 + lane * 4;
    Row<1> rows[2];
#pragma unroll
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c) rows[b].s[0][j][c] = base[b * 128 + j * 32 + c];

    Prefetch<Values, Values * 4> next;
    next.fetch(x, beta, retain, 0, min(tokens, 8U), tid, gridDim.x, blockIdx.x, offset, gate);
    next.publish(stages[0], tid);
    if (tokens > 8)
        next.fetch(x, beta, retain, 8, min(tokens - 8, 8U), tid, gridDim.x, blockIdx.x, offset, gate);
#pragma unroll 1
    for (unsigned first = 0, buf = 0; first < tokens; first += 8, buf ^= 1) {
        __syncthreads(); // previous reads complete and current tile visible
        const unsigned left = tokens - first;
        if (left > 8) next.publish(stages[buf ^ 1], tid);
        if (left > 16)
            next.fetch(x, beta, retain, first + 16, min(left - 16, 8U), tid, gridDim.x, blockIdx.x, offset, gate);
        const Stage &stage = stages[buf];
#pragma unroll 1
        for (int t = 0; t < int(min(left, 8U)); ++t) {
            float y[2];
            Row<1>::advance(rows, stage, t, v, lane, y);
            if (!lane) {
                const auto idx = (std::size_t(first + unsigned(t)) * gridDim.x + blockIdx.x) * 64 + offset + unsigned(v);
                float pair[2];
                for (int b = 0; b < 2; ++b) {
                    const float g = stage.value[t][3][v / 4].x[v % 4 + b];
                    pair[b] = y[b] * rsqrtf(128.f) * (g / (1.f + expf(-g)));
                }
                __builtin_memcpy(__builtin_assume_aligned(raw + idx, 8), pair, sizeof(pair));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c) base[b * 128 + j * 32 + c] = rows[b].s[0][j][c];
}
#endif
} // namespace strix::hip::core::gdp_direct
#undef STRIX_GDP_INLINE
