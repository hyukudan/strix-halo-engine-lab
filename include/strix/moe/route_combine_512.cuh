#pragma once
#include "strix/moe/route_lane.hpp"
#include <cmath>

namespace strix::moe::route512 {
#ifdef __HIPCC__
#define STRIX_ROW_INLINE __device__ __forceinline__
#else
#define STRIX_ROW_INLINE inline
#endif

using Pick = RouteLane16::Head;

STRIX_ROW_INLINE Pick candidate(float score, unsigned id) {
    return score > -INFINITY ? Pick{score, id} : Pick{-INFINITY, 0};
}

STRIX_ROW_INLINE bool before(Pick a, Pick b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// A bitonic stage over one contiguous group of 32 experts.
STRIX_ROW_INLINE Pick exchange(Pick a, Pick b, unsigned lane, unsigned span, unsigned stride) {
    const bool high = ((lane & span) == 0) == ((lane & stride) == 0);
    return before(b, a) == high ? b : a;
}

STRIX_ROW_INLINE float log_sigmoid(float x) {
    return fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
}

// Evaluate transcendental functions across lanes, but preserve the serial
// peak and sum order. Host tests supply the same ten values as arrays.
template<class Read>
STRIX_ROW_INLINE float ordered_peak(Read read) {
    float peak = -INFINITY;
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned j = 0; j < 10; ++j) peak = fmaxf(peak, read(j));
    return peak;
}

template<class Read>
STRIX_ROW_INLINE float ordered_sum(Read read) {
    float sum = 0.f;
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned j = 0; j < 10; ++j) sum += read(j);
    return sum;
}

struct Triple {
    float x, y, z;

    STRIX_ROW_INLINE float squares() const {
        float ss = 0.f;
        ss += x * x;
        ss += y * y;
        ss += z * z;
        return ss;
    }

    STRIX_ROW_INLINE void store(float *out, const float *gain, float inv) const {
        out[0] = x * gain[0] * inv;
        out[256] = y * gain[256] * inv;
        out[512] = z * gain[512] * inv;
    }
};

STRIX_ROW_INLINE Triple combine(const float *slots, const unsigned *map, const float *weights, float scale,
                                unsigned row_index = 0) {
    // Sorted maps contain absolute slot indices across the entire batch.
    const unsigned first = row_index * 10U;
    if (map) map += first;
    else slots += first * 768U;
    weights += first;
    Triple acc{};
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned i = 0; i < 10; ++i) {
        const float *row = slots + (map ? map[i] : i) * 768U;
        const float w = scale * weights[i];
        acc.x += w * row[0];
        acc.y += w * row[256];
        acc.z += w * row[512];
    }
    return acc;
}
#undef STRIX_ROW_INLINE

#ifdef __HIPCC__
struct WaveValue {
    float value;
    __device__ __forceinline__ float operator()(unsigned j) const { return __shfl(value, int(j), 32); }
};

// One wave per group. No group can contribute more than ten global winners.
template<bool ScoreBias>
static __global__ void top10_kernel(const float *logits, const float *bias, unsigned *ids, float *weights) {
    const unsigned row = blockIdx.x;
    logits += row * 512U;
    ids += row * 10U;
    weights += row * 10U;
    __shared__ Pick lists[10][16];
    const unsigned i = threadIdx.x, lane = i & 31U, group = i >> 5;
    Pick p = candidate(ranking_key<ScoreBias>(logits[i], bias[i]), i);
#pragma unroll
    for (unsigned span = 2; span <= 32; span <<= 1) {
#pragma unroll
        for (unsigned d = span / 2; d; d >>= 1) {
            Pick peer{__shfl_xor(p.score, int(d), 32), __shfl_xor(p.id, int(d), 32)};
            p = exchange(p, peer, lane, span, d);
        }
    }
    if (lane < 10) lists[lane][group] = p;
    __syncthreads();
    if (group != 0) return;

    // Each half-wave merges the same 16 lists. Advance only the winning head.
    const unsigned source = lane & 15U;
    unsigned cursor = 0;
    unsigned winner = 0;
#pragma unroll
    for (unsigned j = 0; j < 10; ++j) {
        Pick best = lists[cursor][source];
#pragma unroll
        for (int d = 8; d; d >>= 1) {
            Pick peer{__shfl_xor(best.score, d, 32), __shfl_xor(best.id, d, 32)};
            if (before(peer, best)) best = peer;
        }
        if (lane == j) winner = best.id;
        cursor += unsigned((best.id >> 5) == source);
    }
    const float a = log_sigmoid(logits[winner]);
    const float e = expf(a - ordered_peak(WaveValue{a}));
    const float sum = ordered_sum(WaveValue{e});
    if (lane < 10) {
        ids[lane] = winner;
        weights[lane] = e / sum;
    }
}

template<class BlockSum>
__global__ void combine768_kernel(const float *slots, const unsigned *map, const float *weights,
                                  const float *gain, float *out, float scale, float eps, BlockSum reduce) {
    __shared__ float smem[32];
    const unsigned t = threadIdx.x;
    const Triple acc = combine(slots + t, map, weights, scale, blockIdx.x);
    const float inv = rsqrtf(reduce(acc.squares(), smem) / 768.f + eps);
    acc.store(out + blockIdx.x * 768U + t, gain + t, inv);
}
#endif
} // namespace strix::moe::route512
