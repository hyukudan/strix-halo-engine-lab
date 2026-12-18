#pragma once

#include "strix/tier/shadow_probe.hpp"
#include "strix/cuda/core/lossless_rows.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>

namespace strix::cuda::core {

// Prediction only. One CTA owns a row, with the collapsed stream, attention
// logits and reductions in private shared memory. Never publish model state.
template<class Score>
__global__ void shadow_probe(tier::ShadowInputs v, const unsigned* misses, unsigned k,
                             unsigned* predictions, Score score,
                             const volatile std::uint8_t* tiers = nullptr,
                             const unsigned* next_base = nullptr) {
    const unsigned r = blockIdx.x, t = threadIdx.x;
    const unsigned level = tier::ShadowProbePolicy::tier(*misses);
    unsigned* ids = predictions + r * k;
    if (!level) {
        if (t < k) ids[t] = ~0U;  // ignored advice, keep the promised count
        return;
    }
    extern __shared__ float x[];
    float* scores = x + v.hidden;
    __shared__ float logits[128], partial[256];
    const auto* mix = v.mix + r * 24;
    const auto* res = v.residual + r * 4 * v.hidden;
    for (unsigned i = t; i < v.hidden; i += 256) {
        float ffn = v.shared[r * v.hidden + i];
        for (unsigned j = 0; j < v.top_k; ++j) {
            const unsigned slot = r * v.top_k + j, id = v.ids[slot];
            if (id < v.experts && v.frozen[id] >= 0)
                ffn += v.weights[slot] * v.raw[slot * v.hidden + i];
        }
        float a = 0;
        for (unsigned j = 0; j < 4; ++j) {
            float y = mix[4 + j] * ffn;
            for (unsigned h = 0; h < 4; ++h) y += mix[8 + 4 * h + j] * res[h * v.hidden + i];
            a += mix[j] * y;
        }
        x[i] = a;
    }
    __syncthreads();
    if (level == 2) {
        // A single surrogate query over the committed prefix of the next
        // window. Exclude every speculative row, including earlier draft rows.
        const auto p = v.pos[0];
        const unsigned n = p < 128 ? unsigned(p) : 128;
        const auto key = [&](unsigned j, unsigned i) {
            const auto* entry = v.ring + ((p - n + j) % v.capacity) * 528;
            __nv_fp8_e4m3 code;
            code.__x = entry[i];
            return float(code) * __uint_as_float(unsigned(entry[512 + i / 32]) << 23);
        };
        for (unsigned j = t / 32; j < n; j += 8) {
            float dot = 0;
            for (unsigned i = t % 32; i < 512; i += 32) dot += x[i] * key(j, i);
            for (int d = 16; d; d /= 2) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (!(t % 32)) logits[j] = dot * rsqrtf(512.0F);
        }
        __syncthreads();
        if (!t && n) {
            float peak = logits[0], sum = 0;
            for (unsigned j = 1; j < n; ++j) peak = fmaxf(peak, logits[j]);
            for (unsigned j = 0; j < n; ++j) sum += (logits[j] = expf(logits[j] - peak));
            for (unsigned j = 0; j < n; ++j) logits[j] /= sum;
        }
        __syncthreads();
        for (unsigned i = t; i < 512; i += 256) {
            float a = 0;
            for (unsigned j = 0; j < n; ++j) a += logits[j] * key(j, i);
            for (unsigned col = i; col < v.hidden; col += 512) x[col] += a;
        }
        __syncthreads();
    }
    float ss = 0;
    for (unsigned i = t; i < v.hidden; i += 256) ss += x[i] * x[i];
    partial[t] = ss;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (t < d) partial[t] += partial[t + d];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / v.hidden + 1e-6F);
    for (unsigned i = t; i < v.hidden; i += 256) x[i] *= inv * v.norm[i];
    __syncthreads();
    for (unsigned e = t / 32; e < v.experts; e += 8) {
        float z = 0;
        for (unsigned i = t % 32; i < v.hidden; i += 32) {
            const float w = v.band ? BandRows{v.band, v.pitch}.at(e, i) : v.router[e * v.hidden + i];
            z += w * x[i];
        }
        for (int d = 16; d; d /= 2) z += __shfl_xor_sync(0xffffffff, z, d);
        if (!(t % 32)) scores[e] = score(z) + v.bias[e];
    }
    __syncthreads();
    if (!t) {
        for (unsigned j = 0; j < k; ++j) {
            unsigned best = 0;
            for (unsigned e = 1; e < v.experts; ++e)
                if (scores[e] > scores[best]) best = e;
            // Filter after ranking. A hot winner must not promote a lower-ranked cold guess.
            ids[j] = tiers && tiers[*next_base + best] != 2 ? ~0U : best;
            scores[best] = -CUDART_INF_F;
        }
    }
}

}  // namespace strix::cuda::core
