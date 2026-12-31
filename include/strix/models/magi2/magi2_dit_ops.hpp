#pragma once
#include "magi2_geometry.hpp"
#include <bit>
#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define MAGI2_HD __host__ __device__
#else
#define MAGI2_HD
#endif

// Scalar reference forms. All tensors are contiguous, sequence order, with
// BF16 values carried in float slots. Callers supply decoded FP32 weights.
namespace strix::magi2::dit_ops {
using std::size_t;
inline constexpr size_t width = 6144, wide = 4 * width, dim = 128, queries = 64, groups = 8;
inline constexpr size_t q_width = queries * dim, kv_width = groups * dim, packed = q_width + 2 * kv_width;

MAGI2_HD inline float bf(float x) {
#ifdef __CUDA_ARCH__
    unsigned u = __float_as_uint(x);
    return __uint_as_float((u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U);
#else
    auto u = std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>((u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U);
#endif
}
MAGI2_HD inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
MAGI2_HD inline float dot(const float *x, const float *w, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += x[i] * w[i];
    return sum;
}
MAGI2_HD inline float inv_rms(const float *x, size_t n) {
    return 1.f / sqrtf(dot(x, x, n) / static_cast<float>(n) + 1e-6f);
}

// Null modality selects shared weights. Otherwise one validated index
// (video=0, audio=1, text=2) per row into [3,out,in].
struct Bank {
    const float *data;
    const unsigned *modality = nullptr;
    MAGI2_HD const float *row(size_t t, size_t stride) const {
        return data + (modality ? modality[t] * stride : 0);
    }
};
struct Project {
    Bank weights;
    const float *input;
    float *output;
    size_t in, out;
    bool round = true;
    MAGI2_HD void operator()(size_t i) const {
        size_t t = i / out;
        float y = dot(input + t * in, weights.row(t, in * out) + (i % out) * in, in);
        output[i] = round ? bf(y) : y;
    }
};
struct Norm {
    Bank weights;
    const float *input;
    float *output;
    size_t n;
    MAGI2_HD void operator()(size_t t) const {
        const float *x = input + t * n;
        float scale = inv_rms(x, n);
        for (size_t i = 0; i < n; ++i) {
            float y = x[i] * scale;
            output[t * n + i] = weights.data ? bf(y * weights.row(t, n)[i]) : y;
        }
    }
};

// Final FP32 rows, zero-padded to the audio width. Input is wide Norm without
// weights.
struct Final {
    const unsigned *modality;
    const float *normalized, *video, *audio;
    float *output;
    MAGI2_HD void operator()(size_t i) const {
        size_t t = i / 64, j = i % 64;
        unsigned m = modality[t];
        output[i] = (m == 1 || (m == 0 && j < 48))
                        ? dot(normalized + t * wide, (m == 0 ? video : audio) + j * wide, wide)
                        : 0.f;
    }
};

struct Mix {
    float pre[4], post[4], res[16];
};
MAGI2_HD inline Mix coefficients(const float *logits, const float *bias) {
    Mix m{};
    constexpr float eps = 1e-12f;
    for (int i = 0; i < 4; ++i) {
        m.pre[i] = bf(sigmoid(logits[i] + bias[i]));
        m.post[i] = bf(2.f * sigmoid(logits[4 + i] + bias[4 + i]));
        float *r = m.res + 4 * i;
        for (int j = 0; j < 4; ++j) {
            int k = 8 + 4 * i + j;
            r[j] = logits[k] + bias[k];
        }
        float peak = fmaxf(fmaxf(r[0], r[1]), fmaxf(r[2], r[3]));
        float sum = 0;
        for (int j = 0; j < 4; ++j)
            sum += (r[j] = expf(r[j] - peak));
        for (int j = 0; j < 4; ++j)
            r[j] = r[j] / sum + eps;
    }
    // A complete iteration ends with rows normalized.
    for (int step = 0; step < 40; ++step) {
        int stride = step % 2 ? 1 : 4;
        for (int i = 0; i < 4; ++i) {
            float *p = m.res + i * (4 / stride);
            float sum = 0;
            for (int j = 0; j < 4; ++j)
                sum += p[j * stride];
            for (int j = 0; j < 4; ++j)
                p[j * stride] /= sum + eps;
        }
    }
    for (float &a : m.res)
        a = bf(a);
    return m;
}
struct Prepare {
    const float *logits, *bias;
    Mix *mixes;
    MAGI2_HD void operator()(size_t t) const { mixes[t] = coefficients(logits + t * 24, bias); }
};
// One feature across four streams per invocation, safe for in-place post.
struct Streams {
    float *hidden, *branch;
    const Mix *mixes;
    bool post;
    MAGI2_HD void operator()(size_t i) const {
        size_t t = i / width;
        float *p = hidden + t * wide + i % width;
        const Mix &m = mixes[t];
        float x[4];
        for (size_t j = 0; j < 4; ++j)
            x[j] = p[j * width];
        if (!post)
            branch[i] = bf(dot(x, m.pre, 4));
        else
            for (size_t j = 0; j < 4; ++j)
                p[j * width] = bf(dot(x, m.res + j * 4, 4) + m.post[j] * branch[i]);
    }
};

// In-place on [Q | K | V]. SandAI magi2.py:110-115,159-160 rotates only the first
// 96 channels as pairs (j, j+48) and preserves normalized channels 96..127.
// RoPE table keeps 128-wide row stride: sin at j, cos at j + dim/2.
struct Rotate {
    float *qkv;
    Bank q_norm, k_norm;
    const float *rope;
    MAGI2_HD void operator()(size_t i) const {
        size_t t = i / (queries + groups), h = i % (queries + groups);
        float *x = qkv + t * packed + h * dim;
        const float *w = (h < queries ? q_norm : k_norm).row(t, dim);
        float scale = inv_rms(x, dim);
        constexpr size_t rotary_half = 48;
        for (size_t j = 0; j < rotary_half; ++j) {
            size_t k = j + rotary_half;
            float a = x[j] * scale * w[j], b = x[k] * scale * w[k];
            float s = rope[t * dim + j], c = rope[t * dim + j + dim / 2];
            x[j] = bf(a * c - b * s);
            x[k] = bf(b * c + a * s);
        }
        for (size_t j = 2 * rotary_half; j < dim; ++j) {
            x[j] = bf(x[j] * scale * w[j]);
        }
    }
};
// Noncausal, unpadded rows. Online softmax uses one accumulator per
// value channel. Sink has no value and acts after BF16 attention.
struct Attend {
    const float *qkv, *sinks, *gate;
    float *output;
    size_t rows;
    MAGI2_HD void operator()(size_t i) const {
        size_t start = (i % 4) * 32;
        i /= 4;
        size_t h = i % queries;
        const float *q = qkv + i / queries * packed + h * dim;

        float acc[32]{}, peak = 0, sum = 0;
        for (size_t t = 0; t < rows; ++t) {
            const float *k = qkv + t * packed + q_width + (h / (queries / groups)) * dim;
            float z = dot(q, k, dim) / sqrtf(float(dim));
            float next = t ? fmaxf(z, peak) : z;
            float keep = t ? expf(peak - next) : 0.f;
            float add = expf(z - next);
            for (size_t j = 0; j < 32; ++j)
                acc[j] = acc[j] * keep + add * k[kv_width + start + j];
            sum = sum * keep + add;
            peak = next;
        }
        float mass = sigmoid(peak + logf(sum) - sinks[h]), g = sigmoid(gate[i]);
        for (size_t j = 0; j < 32; ++j)
            output[i * dim + start + j] = bf(bf(bf(acc[j] / sum) * mass) * g);
    }
};

// Split input [T,16,512], router [16,256,512]. Output in head-major
// capture order, with local IDs (add 256*h for the global bank).
struct Route {
    const float *split, *weights, *bias;
    unsigned *ids;
    float *probs;
    size_t rows;
    MAGI2_HD void operator()(size_t i) const {
        size_t h = i / rows, t = i % rows;
        const float *x = split + (t * router_heads + h) * 512;
        float rank[8]{}, score[8]{};
        unsigned *selected = ids + i * 8;
        for (unsigned e = 0; e < experts_per_head; ++e) {
            size_t k = h * experts_per_head + e;
            float p = sigmoid(dot(x, weights + k * 512, 512)), r = p + bias[k];
            unsigned j = e < 8 ? e : 8;
            while (j && r > rank[j - 1]) {
                if (j < 8) {
                    rank[j] = rank[j - 1];
                    score[j] = score[j - 1];
                    selected[j] = selected[j - 1];
                }
                --j;
            }
            if (j < 8) {
                rank[j] = r;
                score[j] = p;
                selected[j] = e;
            }
        }
        float sum = 0;
        for (float p : score)
            sum += p;
        for (size_t j = 0; j < 8; ++j)
            probs[i * 8 + j] = score[j] / fmaxf(sum, 1e-12f) * default_route_scale;
    }
};
} // namespace strix::magi2::dit_ops
#undef MAGI2_HD
