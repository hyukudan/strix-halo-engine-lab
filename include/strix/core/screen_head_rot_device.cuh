#pragma once
#include "screen_head_rot.hpp"

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace strix::core::screen_head_rot {
struct Index {
    unsigned signs[rows * (width / 32)];
    float scale[2][rows], column[width], mean[width];
    Envelope env[2];
    unsigned invalid;
};
struct Candidate { unsigned id; float dot; };
struct Workspace {
    float upper[rows];
    Candidate candidates[rows];
    unsigned ids[limit], planes[96][5];
    float step, add[2];
    int bias[2];
    unsigned count, kept, invalid;
    Winner probes[shards];
};

struct Barrier {
    __device__ void operator()() const { __syncthreads(); }
};

template<bool Max = false>
__device__ inline float reduce(float x) {
    __shared__ float buf[tile];
    unsigned t = threadIdx.x;
    buf[t] = x;
    __syncthreads();
    for (unsigned h = tile / 2; h; h /= 2) {
        if (t < h) buf[t] = Max ? fmaxf(buf[t], buf[t+h]) : buf[t] + buf[t+h];
        __syncthreads();
    }
    const float result = buf[0];
    __syncthreads();
    return result;
}

// One-time inverse RMS equalization. Keep the reciprocal on the query side.
template<class Head>
__global__ void columns(Index *idx, Head head) {
    const unsigned i = blockIdx.x;
    float sum = 0, sq = 0;
    for (unsigned r = threadIdx.x; r < rows; r += tile) {
        const float w = head.weight(r, i);
        sum += w;
        sq += w*w;
    }
    sum = reduce(sum);
    sq = reduce(sq);
    if (!threadIdx.x) {
        const float s = sq > 0 ? sqrtf(float(rows) / sq) : 1.f;
        idx->column[i] = s;
        idx->mean[i] = sum * s / rows;
    }
}

static __global__ void normalize(Index *idx) {
    float sq = 0;
    for (unsigned i = threadIdx.x; i < width; i += tile) sq += idx->mean[i]*idx->mean[i];
    sq = reduce(sq);
    for (unsigned i = threadIdx.x; i < width; i += tile)
        idx->mean[i] *= sq > 0 ? rsqrtf(sq) : 0.f;
    if (!threadIdx.x) {
        idx->env[0] = idx->env[1] = {};
        idx->invalid = 0;
    }
}

template<bool Query>
__device__ inline void transform(const Index *idx, float *v, float *tmp) {
    float dot = 0;
    for (unsigned i = threadIdx.x; i < width; i += tile) {
        v[i] = Query ? v[i] / idx->column[i] : v[i] * idx->column[i];
        dot += v[i] * idx->mean[i];
    }
    dot = reduce(dot) * ((Query ? 1.f / damping : damping) - 1.f);
    for (unsigned i = threadIdx.x; i < width; i += tile) v[i] += dot * idx->mean[i];
    __syncthreads();
    rotate(v, tmp, threadIdx.x, tile, Barrier{});
}

template<unsigned Bits, class Head>
__global__ void encode(Index *idx, Head head) {
    __shared__ float v[width], tmp[width];
    const unsigned t = threadIdx.x, r = blockIdx.x;
    for (unsigned i = t; i < width; i += tile) v[i] = head.weight(r, i);
    transform<false>(idx, v, tmp);
    float sq = 0, first = 0, last = 0;
    for (unsigned i = t; i < width; i += tile) {
        sq += v[i]*v[i];
        (i < Bits ? first : last) += fabsf(v[i]);
    }
    sq = reduce(sq);
    first = reduce(first);
    last = reduce(last);
    if (t < 96) {
        unsigned bits = 0;
        for (unsigned j = 0; j < 32; ++j) bits |= unsigned(v[t*32+j] >= 0) << j;
        using Layout = Split<Bits>;
        idx->signs[t < Layout::first ? Layout::scan_offset(r,t)
                                    : Layout::tail_offset(r,t-Layout::first)] = bits;
    }
    if (t < 2) {
        const float l1 = first + (t ? last : 0.f);
        // Padded zero rows have an exact zero logit, even for negative cuts.
        if (sq == 0.f && l1 == 0.f) {
            idx->scale[t][r] = 0.f;
            return;
        }
        const float f = sq / l1;
        idx->scale[t][r] = f;
        if (!(f > 0 && isfinite(f))) {
            atomicExch(&idx->invalid, 1U);
            return;
        }
        const Envelope e = residual(sq, l1, t ? width : Bits);
        atomicMax(reinterpret_cast<unsigned *>(&idx->env[t].a), __float_as_uint(e.a));
        atomicMax(reinterpret_cast<unsigned *>(&idx->env[t].b), __float_as_uint(e.b));
    }
}

template<unsigned Bits, bool ResetBad>
static __global__ void prepare(const Index *idx, Workspace *s, const float *x, unsigned *bad, float sigma) {
    __shared__ float v[width], tmp[width];
    const unsigned t = threadIdx.x;
    for (unsigned i = t; i < width; i += tile) v[i] = x[i];
    transform<true>(idx, v, tmp);
    float sq = 0, peak = 0;
    for (unsigned i = t; i < width; i += tile) {
        sq += v[i]*v[i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
    const float norm = sqrtf(reduce(sq));
    const float step = reduce<true>(peak) / 15.f;
    if (!t) {
        if constexpr (ResetBad) *bad = 0;
        s->invalid = idx->invalid || !isfinite(norm) || !(step > 0);
        s->count = s->kept = 0;
        s->step = step;
        for (unsigned k = 0; k < 2; ++k) s->add[k] = idx->env[k].allowance(norm, step, sigma);
    }
    int qsum = 0;
    if (t < 96) {
        unsigned planes[5]{};
        for (unsigned j = 0; j < 32; ++j) {
            unsigned i = t*32+j;
            const int value = quantize(v[i], step, i ^ mix(__float_as_uint(norm)));
            qsum += value;
            const unsigned q = unsigned(value);
            for (unsigned p = 0; p < 5; ++p) planes[p] |= ((q >> p) & 1U) << j;
        }
        for (unsigned p = 0; p < 5; ++p) s->planes[t][p] = planes[p];
    }
    const float first = reduce(t < Split<Bits>::first ? float(qsum) : 0.f);
    const float last = reduce(t >= Split<Bits>::first ? float(qsum) : 0.f);
    if (!t) {
        s->bias[0] = int(first);
        s->bias[1] = int(last);
    }
}

template<unsigned Bits, bool Tail>
__device__ inline float sketch(const unsigned *bits, const Workspace *s, unsigned r) {
    using Layout = Split<Bits>;
    constexpr unsigned Start = Tail ? Layout::first : 0;
    constexpr unsigned Words = Tail ? Layout::last : Layout::first;
    int sum = 0;
    for (unsigned j = 0; j < Words; ++j) {
        const unsigned sign = bits[Tail ? Layout::tail_offset(r,j) : Layout::scan_offset(r,j)];
        for (unsigned p = 0; p < 5; ++p) {
            const unsigned q = s->planes[Start+j][p];
            sum += plane_weight(p) * int(__popc(sign & q));
        }
    }
    return float(2 * sum - s->bias[Start != 0]) * s->step;
}

template<unsigned Bits>
static __global__ void scan(const Index *idx, Workspace *s) {
    const unsigned r = blockIdx.x * tile + threadIdx.x;
    const float upper = idx->scale[0][r] * (sketch<Bits,false>(idx->signs,s,r) + s->add[0]);
    if (!isfinite(upper)) atomicExch(&s->invalid, 1U);
    s->upper[r] = upper;
}

template<class Head>
__global__ void threshold(Workspace *s, Head head, const float *x, unsigned *bad) {
    __shared__ Winner buf[tile];
    const unsigned t = threadIdx.x;
    Winner w{-INFINITY, 0};
    for (unsigned j = t; j < 1024; j += tile) {
        unsigned i = blockIdx.x * 1024 + j;
        w = best(w, {s->upper[i], i});
    }
    buf[t] = w;
    __syncthreads();
    for (unsigned h = tile/2; h; h /= 2) {
        if (t < h) buf[t] = best(buf[t], buf[t+h]);
        __syncthreads();
    }
    if (t < 32) {
        unsigned id = buf[0].id;
        float score = head.score(x,id,bad);
        if (!t) s->probes[blockIdx.x] = {score,id};
    }
}

static __global__ void compact(const Index *idx, Workspace *s, float margin) {
    const unsigned t = threadIdx.x, r = blockIdx.x * tile + t;
    const float cut = reduce<true>(s->probes[t].score) + margin;

    const float upper = s->upper[r];
    if (upper >= cut) {
        const unsigned pos = atomicAdd(&s->count, 1U);
        const float f = idx->scale[0][r];
        s->candidates[pos] = {r, f == 0.f ? 0.f : upper / f - s->add[0]};
    }
}

template<unsigned Bits>
static __global__ void refine(const Index *idx, Workspace *s, float margin) {
    const float cut = reduce<true>(s->probes[threadIdx.x].score) + margin;
    for (unsigned i = blockIdx.x * tile + threadIdx.x; i < s->count; i += gridDim.x * tile) {
        Candidate c = s->candidates[i];
        float dot = c.dot + sketch<Bits,true>(idx->signs,s,c.id);
        const float upper = idx->scale[1][c.id] * (dot + s->add[1]);
        if (!isfinite(upper)) atomicExch(&s->invalid, 1U);
        if (upper >= cut) {
            unsigned pos = atomicAdd(&s->kept, 1U);
            if (pos < limit) s->ids[pos] = c.id;
        }
    }
}

// Fixed grid for graph replay. Retain probes even if their own bounds undershoot.
template<class Head>
__global__ void rescore(Workspace *s, Head head, const float *x, unsigned *bad,
                        float *values, unsigned *ids) {
    __shared__ Winner buf[waves];
    const unsigned t = threadIdx.x, warp = t / 32;
    const unsigned block = blockIdx.x, i = block * waves + warp;
    const unsigned kept = s->kept;
    Winner w{-INFINITY, 0};
    if (fallback(kept, s->invalid != 0)) {
        // Each pass covers a contiguous band, with one row per wave.
        for (unsigned r = i; r < rows; r += partials * waves)
            w = best(w, {head.score(x,r,bad), r});
    } else {
        // Replay reuses partials. Clear inactive blocks before the fixed-size final.
        if (block >= shards && block * waves >= kept) {
            if (!t) {
                values[block] = w.score;
                ids[block] = w.id;
            }
            return;
        }
        if (block < shards) w = s->probes[block];
        if (i < kept) {
            const unsigned id = s->ids[i];
            w = best(w, {head.score(x,id,bad), id});
        }
    }
    if (!(t % 32)) buf[warp] = w;
    __syncthreads();
    if (!t) {
        for (unsigned j = 1; j < waves; ++j) w = best(w, buf[j]);
        values[blockIdx.x] = w.score;
        ids[blockIdx.x] = w.id;
    }
}

// Freeze the index layout across construction, eager launches and graph capture.
inline unsigned active_prefix() {
    static const unsigned bits = configured_prefix();
    return bits;
}

template<class Head>
hipError_t build(Index *idx, Head head, hipStream_t stream) {
    const unsigned bits = active_prefix();
    columns<<<width,tile,0,stream>>>(idx,head);
    normalize<<<1,tile,0,stream>>>(idx);
    if (bits == 1536) encode<1536><<<rows,tile,0,stream>>>(idx,head);
    else encode<2048><<<rows,tile,0,stream>>>(idx,head);
    return hipGetLastError();
}

template<unsigned Bits, bool ResetBad, class Head>
hipError_t launch_split(const Index *idx, Workspace *s, Head head, const float *x, unsigned *bad,
                  float *values, unsigned *ids, float sigma, hipStream_t stream) {
    constexpr float margin = 0.f; // greedy only
    prepare<Bits, ResetBad><<<1,tile,0,stream>>>(idx,s,x,bad,sigma);
    scan<Bits><<<rows/tile,tile,0,stream>>>(idx,s);
    threshold<<<shards,tile,0,stream>>>(s,head,x,bad);
    compact<<<rows/tile,tile,0,stream>>>(idx,s,margin);
    refine<Bits><<<64,tile,0,stream>>>(idx,s,margin);
    rescore<<<partials,tile,0,stream>>>(s,head,x,bad,values,ids);
    return hipGetLastError();
}

template<bool ResetBad = true, class Head>
hipError_t launch(const Index *idx, Workspace *s, Head head, const float *x, unsigned *bad,
                  float *values, unsigned *ids, float sigma, hipStream_t stream) {
    if (active_prefix() == 1536)
        return launch_split<1536, ResetBad>(idx,s,head,x,bad,values,ids,sigma,stream);
    return launch_split<2048, ResetBad>(idx,s,head,x,bad,values,ids,sigma,stream);
}

// Only the first prepare clears the batch error flag. Stream order allows
// the second prepare to reset counters after the first rescore completes.
template<class Head>
hipError_t launch_pair(const Index *idx, Workspace *s, Head head, const float *hidden, unsigned *bad,
                       float *values, unsigned *ids, float sigma, hipStream_t stream) {
    const auto a = row_at(0, hidden, values, ids);
    const auto b = row_at(1, hidden, values, ids);
    const auto status = launch(idx, s, head, a.hidden, bad, a.values, a.ids, sigma, stream);
    if (status != hipSuccess) return status;
    return launch<false>(idx, s, head, b.hidden, bad, b.values, b.ids, sigma, stream);
}
} // namespace strix::core::screen_head_rot
#endif
