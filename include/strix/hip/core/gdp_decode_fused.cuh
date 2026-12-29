#pragma once

#include <cmath>
#ifdef __HIPCC__
#include "core/gdp_prepare.cuh"
#define STRIX_GDP_STEP __device__ __forceinline__
#else
#define STRIX_GDP_STEP inline
#endif

namespace strix::hip::core::gdp_decode {

struct Inputs {
    const float *q, *k, *v, *taps, *beta, *decay, *log_a, *bias, *gate, *gain;
    unsigned heads;
    float rms_eps;
};

struct Scratch {
    alignas(16) float x[704];
    float beta[3], retain, y[64];
};

// Segments are Q, three K and three V. Taps follow projection order,
// while live history and the normalized features are head-major.
STRIX_GDP_STEP float channel(const Inputs &a, float *history, unsigned h, unsigned seg, unsigned d, unsigned slot,
                             bool ring) {
    const unsigned i = seg < 4 ? seg * 128 + d : 512 + (seg - 4) * 64 + d;
    const unsigned src =
        seg < 4 ? (seg * a.heads + h) * 128 + d : a.heads * 512 + ((seg - 4) * a.heads + h) * 64 + d;
    const float cur = seg == 0 ? a.q[src] : seg < 4 ? a.k[src - a.heads * 128] : a.v[src - a.heads * 512];
    float *p = history + (h * 704 + i) * 4;
    float sum = 0.f;
    for (unsigned t = 0; t < 3; ++t) {
        const float old = p[(slot + t + 1) & 3U];
        sum = fmaf(old, a.taps[src * 4 + t], sum);
        if (!ring)
            p[t] = old;
    }
    p[ring ? slot : 3] = cur;
    sum = fmaf(cur, a.taps[src * 4 + 3], sum);
    return sum / (1.f + expf(-sum));
}

STRIX_GDP_STEP void gates(const Inputs &a, Scratch &s, unsigned h) {
    const float dt = a.decay[h] + a.bias[h];
    s.retain = expf(fmaxf(-20.f, -expf(a.log_a[h]) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
    for (unsigned r = 0; r < 3; ++r)
        s.beta[r] = 1.f / (1.f + expf(-a.beta[r * a.heads + h]));
}

STRIX_GDP_STEP float l2_scale(float sum) {
    return 1.f / sqrtf(sum + 1e-6f);
}

STRIX_GDP_STEP float rms_denom(float total, float eps) {
    return sqrtf(total / 64.f + eps);
}

template <class Vec> STRIX_GDP_STEP float dot(const float *k, Vec s) {
    return fmaf(k[0], s.x, fmaf(k[1], s.y, fmaf(k[2], s.z, k[3] * s.w)));
}

template <class Vec> STRIX_GDP_STEP void reflect(Vec &s, const float *k, float value, float sum, float beta) {
    const float d = (value - sum) * beta;
    s.x = fmaf(k[0], d, s.x);
    s.y = fmaf(k[1], d, s.y);
    s.z = fmaf(k[2], d, s.z);
    s.w = fmaf(k[3], d, s.w);
}

STRIX_GDP_STEP float gated(float sum, float g) {
#ifdef __HIPCC__
    const float e = __expf(-g);
#else
    const float e = expf(-g);
#endif
    return sum * (1.f / sqrtf(128.f)) * (g / (1.f + e));
}

#ifdef __HIPCC__
// C=1, wave32, one 256-thread block per head. Lane supplies the existing
// state storage codec. A null phase selects canonical shifted history.
template <class Lane>
__global__ void __launch_bounds__(256) fused(Inputs a, float *history, unsigned *phase, void *memory, float *out) {
    using strix::core::act_q8_1::warp_sum32;
    using strix::core::gdp::lane_zero;
    __shared__ Scratch s;
    const unsigned h = blockIdx.x, w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (w == 7) {
        if (!l)
            gates(a, s, h);
    } else {
        const unsigned slot = phase ? strix::core::gdp::take_phase<false>(phase, h, w, l) : 0;
        const unsigned base = w < 4 ? w * 128 : 512 + (w - 4) * 64;
        float x[4], ss = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (w >= 4 && j >= 2)
                continue;
            x[j] = channel(a, history, h, w, l + 32 * j, slot, phase != nullptr);
            if (w < 4)
                ss = fmaf(x[j], x[j], ss);
        }
        const float inv = w < 4 ? l2_scale(lane_zero(warp_sum32(ss))) : 1.f;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (w < 4 || j < 2)
                s.x[base + l + 32 * j] = w < 4 ? x[j] * inv : x[j];
    }
    __syncthreads();

    auto *rows = static_cast<typename Lane::Pack *>(memory);
    for (unsigned v = w; v < 64; v += 8) {
        const unsigned b = h * 64 + v;
        float4 u = Lane::unpack(rows[b * 32 + l]);
        u.x *= s.retain;
        u.y *= s.retain;
        u.z *= s.retain;
        u.w *= s.retain;
#pragma unroll
        for (unsigned r = 0; r < 3; ++r) {
            const float *k = s.x + (r + 1) * 128 + l * 4;
            float sum = dot(k, u);
#pragma unroll
            for (int d = 16; d; d >>= 1)
                sum += __shfl_xor(sum, d, 32);
            reflect(u, k, s.x[512 + r * 64 + v], sum, s.beta[r]);
        }
        const float sum = warp_sum32(dot(s.x + l * 4, u));
        if (!l)
            s.y[v] = gated(sum, a.gate[b]);
        rows[b * 32 + l] = Lane::pack(u);
    }
    __syncthreads();
    if (!w) {
        const float lo = s.y[l], hi = s.y[l + 32];
        const float total = lane_zero(warp_sum32(lo * lo) + warp_sum32(hi * hi));
        const float denom = rms_denom(total, a.rms_eps);
        const unsigned b = h * 64 + l;
        out[b] = lo * a.gain[b] / denom;
        out[b + 32] = hi * a.gain[b + 32] / denom;
    }
}
#endif
} // namespace strix::hip::core::gdp_decode
#undef STRIX_GDP_STEP
