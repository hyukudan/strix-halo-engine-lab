#pragma once
#include "screen_head_rot.hpp"
#include <type_traits>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace strix::core::screen_head_rot {
#ifdef __HIPCC__
using Stream = hipStream_t;
using Error = hipError_t;
inline constexpr Error success = hipSuccess;
inline Error launch_status() { return hipGetLastError(); }
#else
using Stream = cudaStream_t;
using Error = cudaError_t;
inline constexpr Error success = cudaSuccess;
inline Error launch_status() { return cudaGetLastError(); }
#endif

// Only legacy Nano buffers use the process-wide prefix switch.
struct Nano : Config<> {};
template<class C>
struct IndexFor {
    unsigned signs[C::size * C::words];
    float scale[2][C::size], column[C::columns], mean[C::columns];
    Envelope env[2];
    unsigned invalid;
};
struct Candidate { unsigned id; float dot; };
template<class C>
struct RowState {
    float upper[C::size];
    Candidate candidates[C::size];
    unsigned ids[limit];
    unsigned count, kept, invalid;
    Winner probes[C::probes];
};

template<class C>
struct WorkspaceFor {
    QueryFor<C> queries[max_batch];
    RowState<C> state[max_batch];
};

using Index = IndexFor<Nano>;
using Workspace = WorkspaceFor<Nano>;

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
template<class Head, class C>
__global__ void columns(IndexFor<C> *idx, Head head) {
    const unsigned i = blockIdx.x;
    float sum = 0, sq = 0;
    for (unsigned r = threadIdx.x; r < C::size; r += tile) {
        const float w = head.weight(r, i);
        sum += w;
        sq += w*w;
    }
    sum = reduce(sum);
    sq = reduce(sq);
    if (!threadIdx.x) {
        const float s = sq > 0 ? sqrtf(float(C::size) / sq) : 1.f;
        idx->column[i] = s;
        idx->mean[i] = sum * s / C::size;
    }
}

template<class C>
static __global__ void normalize(IndexFor<C> *idx) {
    float sq = 0;
    for (unsigned i = threadIdx.x; i < C::columns; i += tile) sq += idx->mean[i]*idx->mean[i];
    sq = reduce(sq);
    for (unsigned i = threadIdx.x; i < C::columns; i += tile)
        idx->mean[i] *= sq > 0 ? rsqrtf(sq) : 0.f;
    if (!threadIdx.x) {
        idx->env[0] = idx->env[1] = {};
        idx->invalid = 0;
    }
}

template<bool Query, class C>
__device__ inline void transform(const IndexFor<C> *idx, float *v, float *tmp) {
    float dot = 0;
    for (unsigned i = threadIdx.x; i < C::columns; i += tile) {
        v[i] = Query ? v[i] / idx->column[i] : v[i] * idx->column[i];
        dot += v[i] * idx->mean[i];
    }
    dot = reduce(dot) * ((Query ? 1.f / damping : damping) - 1.f);
    for (unsigned i = threadIdx.x; i < C::columns; i += tile) v[i] += dot * idx->mean[i];
    __syncthreads();
    rotate<C::columns>(v, tmp, threadIdx.x, tile, Barrier{});
}

template<unsigned Bits, class Head, class C>
__global__ void encode(IndexFor<C> *idx, Head head) {
    static_assert(C::words <= tile);
    __shared__ float v[C::columns], tmp[C::columns];
    const unsigned t = threadIdx.x, r = blockIdx.x;
    for (unsigned i = t; i < C::columns; i += tile) v[i] = head.weight(r, i);
    transform<false>(idx, v, tmp);
    float sq = 0, first = 0, last = 0;
    for (unsigned i = t; i < C::columns; i += tile) {
        sq += v[i]*v[i];
        (i < Bits ? first : last) += fabsf(v[i]);
    }
    sq = reduce(sq);
    first = reduce(first);
    last = reduce(last);
    if (t < C::words) {
        unsigned bits = 0;
        for (unsigned j = 0; j < 32; ++j) bits |= unsigned(v[t*32+j] >= 0) << j;
        using Layout = Split<Bits, C::columns, C::size>;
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
        const Envelope e = residual(sq, l1, t ? C::columns : Bits);
        atomicMax(reinterpret_cast<unsigned *>(&idx->env[t].a), __float_as_uint(e.a));
        atomicMax(reinterpret_cast<unsigned *>(&idx->env[t].b), __float_as_uint(e.b));
    }
}

template<unsigned Bits, bool ResetBad, class C>
static __global__ void prepare(const IndexFor<C> *idx, WorkspaceFor<C> *ws, const float *x, unsigned *bad, float sigma) {
    static_assert(C::words <= tile);
    __shared__ float v[C::columns], tmp[C::columns];
    const unsigned t = threadIdx.x;
    auto *s = &ws->state[blockIdx.x];
    auto &qrow = ws->queries[blockIdx.x];
    x += blockIdx.x * C::columns;
    for (unsigned i = t; i < C::columns; i += tile) v[i] = x[i];
    transform<true>(idx, v, tmp);
    float sq = 0, peak = 0;
    for (unsigned i = t; i < C::columns; i += tile) {
        sq += v[i]*v[i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
    const float norm = sqrtf(reduce(sq));
    const float step = reduce<true>(peak) / 15.f;
    if (!t) {
        if (ResetBad && !blockIdx.x) *bad = 0;
        s->invalid = idx->invalid || !isfinite(norm) || !(step > 0);
        s->count = s->kept = 0;
        qrow.step = step;
        for (unsigned k = 0; k < 2; ++k) qrow.add[k] = idx->env[k].template allowance<C::columns>(norm, step, sigma);
    }
    int qsum = 0;
    if (t < C::words) {
        unsigned planes[5]{};
        for (unsigned j = 0; j < 32; ++j) {
            unsigned i = t*32+j;
            const int value = quantize(v[i], step, i ^ mix(__float_as_uint(norm)));
            qsum += value;
            const unsigned q = unsigned(value);
            for (unsigned p = 0; p < 5; ++p) planes[p] |= ((q >> p) & 1U) << j;
        }
        for (unsigned p = 0; p < 5; ++p) qrow.planes[t][p] = planes[p];
    }
    const float first = reduce(t < Split<Bits, C::columns, C::size>::first ? float(qsum) : 0.f);
    const float last = reduce(t >= Split<Bits, C::columns, C::size>::first ? float(qsum) : 0.f);
    if (!t) {
        qrow.bias[0] = int(first);
        qrow.bias[1] = int(last);
    }
}

template<unsigned Bits, class C>
__device__ inline float tail_sketch(const unsigned *bits, const QueryFor<C> *q, unsigned r) {
    using Layout = Split<Bits, C::columns, C::size>;
    int sum = 0;
    for (unsigned j = 0; j < Layout::last; ++j) {
        const unsigned sign = bits[Layout::tail_offset(r,j)];
        for (unsigned p = 0; p < 5; ++p)
            sum += plane_weight(p) * int(__popc(sign & q->planes[Layout::first+j][p]));
    }
    return float(2 * sum - q->bias[1]) * q->step;
}

template<unsigned Bits, unsigned N, class C>
static __global__ void scan(const IndexFor<C> *idx, WorkspaceFor<C> *ws) {
    const unsigned r = blockIdx.x * tile + threadIdx.x;
    if (r >= C::size) return;
    float upper[N];
    prefix_upper<Bits>(idx->signs, r, idx->scale[0][r], ws->queries, upper);
    for (unsigned m = 0; m < N; ++m) {
        auto &s = ws->state[m];
        if (!isfinite(upper[m])) atomicExch(&s.invalid, 1U);
        s.upper[r] = upper[m];
    }
}

template<bool Batched = false, class Head, class C>
__global__ void threshold(RowState<C> *s, Head head, const float *x, unsigned *bad) {
    if constexpr (Batched) {
        s += blockIdx.y;
        x += blockIdx.y * C::columns;
    }
    __shared__ Winner buf[tile];
    const unsigned t = threadIdx.x;
    Winner w{-INFINITY, 0};
    for (unsigned j = t; j < 1024; j += tile) {
        unsigned i = blockIdx.x * 1024 + j;
        if (i < C::size) w = best(w, {s->upper[i], i});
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

template<class C>
__device__ inline float probe_max(const RowState<C> *s) {
    float x = -INFINITY;
    for (unsigned i = threadIdx.x; i < C::probes; i += tile) x = fmaxf(x, s->probes[i].score);
    return reduce<true>(x);
}

template<class C>
static __global__ void compact(const IndexFor<C> *idx, RowState<C> *s, const QueryFor<C> *q, float margin) {
    const unsigned t = threadIdx.x, r = blockIdx.x * tile + t;
    const float cut = probe_max(s) + margin;

    if (r >= C::size) return;
    const float upper = s->upper[r];
    if (upper >= cut) {
        const unsigned pos = atomicAdd(&s->count, 1U);
        const float f = idx->scale[0][r];
        s->candidates[pos] = {r, f == 0.f ? 0.f : upper / f - q->add[0]};
    }
}

template<unsigned Bits, class C>
static __global__ void refine(const IndexFor<C> *idx, RowState<C> *s, const QueryFor<C> *q, float margin) {
    const float cut = probe_max(s) + margin;
    for (unsigned i = blockIdx.x * tile + threadIdx.x; i < s->count; i += gridDim.x * tile) {
        Candidate c = s->candidates[i];
        float dot = c.dot + tail_sketch<Bits>(idx->signs,q,c.id);
        const float upper = idx->scale[1][c.id] * (dot + q->add[1]);
        if (!isfinite(upper)) atomicExch(&s->invalid, 1U);
        if (upper >= cut) {
            unsigned pos = atomicAdd(&s->kept, 1U);
            if (pos < limit) s->ids[pos] = c.id;
        }
    }
}

// Fuse both cuts and overwrite every bitmap word, including empty words on replay.
// Reuse the candidate scratch. No additional storage or graph-time allocation.
template<unsigned Bits, class C>
static __global__ void filter_ordered(const IndexFor<C> *idx, WorkspaceFor<C> *ws, float margin) {
    auto &s = ws->state[blockIdx.y];
    const auto &q = ws->queries[blockIdx.y];
    const unsigned r = blockIdx.x * tile + threadIdx.x;
    const float cut = probe_max(&s) + margin;
    bool keep = false;
    if (r < C::size && s.upper[r] >= cut) {
        const float f = idx->scale[0][r];
        const float prefix = f == 0.f ? 0.f : s.upper[r] / f - q.add[0];
        const float dot = prefix + tail_sketch<Bits>(idx->signs, &q, r);
        const float upper = idx->scale[1][r] * (dot + q.add[1]);
        if (!isfinite(upper)) atomicExch(&s.invalid, 1U);
        keep = upper >= cut;
    }
#ifdef __HIPCC__
    const unsigned mask = static_cast<unsigned>(__ballot(keep) >> (threadIdx.x % warpSize / 32 * 32));
#else
    const unsigned mask = __ballot_sync(0xffffffffU, keep);
#endif
    if (r < C::size && r % 32 == 0) s.candidates[r / 32].id = mask;
}

// One block per slot. Scan range counts, then enumerate set bits low to high.
// Keep the full count for fallback even when the bounded ID array fills.
template<class C>
static __global__ void emit_ordered(WorkspaceFor<C> *ws) {
    using Layout = OrderedLayout<C>;
    auto &s = ws->state[blockIdx.x];
    const unsigned t = threadIdx.x;
    const unsigned first = Layout::begin(t), end = Layout::begin(t + 1);
    unsigned count = 0;
    for (unsigned j = first; j < end; ++j) count += __popc(s.candidates[j].id);
    __shared__ unsigned sums[tile];
    unsigned total = count;
    sums[t] = total;
    __syncthreads();
    for (unsigned h = 1; h < tile; h *= 2) {
        if (t >= h) total += sums[t - h];
        __syncthreads();
        sums[t] = total;
        __syncthreads();
    }
    if (t == tile - 1) s.kept = total;
    if (sums[tile - 1] > limit) return;
    unsigned pos = total - count;
    for (unsigned j = first; j < end; ++j)
        pos = Layout::emit(j, s.candidates[j].id, s.ids, pos);
}

// Fixed grid for graph replay. Retain probes even if their own bounds undershoot.
template<bool Batched = false, class Head, class C>
__global__ void rescore(RowState<C> *s, Head head, const float *x, unsigned *bad,
                        float *values, unsigned *ids) {
    if constexpr (Batched) {
        s += blockIdx.y;
        x += blockIdx.y * C::columns;
        values += blockIdx.y * partials;
        ids += blockIdx.y * partials;
    }
    __shared__ Winner buf[waves];
    const unsigned t = threadIdx.x, warp = t / 32;
    const unsigned block = blockIdx.x, i = block * waves + warp;
    const unsigned kept = s->kept;
    Winner w{-INFINITY, 0};
    if (fallback(kept, s->invalid != 0)) {
        // Each pass covers a contiguous band, with one row per wave.
        for (unsigned r = i; r < C::size; r += partials * waves)
            w = best(w, {head.score(x,r,bad), r});
    } else {
        // Replay reuses partials. Clear inactive blocks before the fixed-size final.
        if (block >= C::probes && block * waves >= kept) {
            if (!t) {
                values[block] = w.score;
                ids[block] = w.id;
            }
            return;
        }
        if (block < C::probes) w = s->probes[block];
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

template<class Head, class C>
Error build(IndexFor<C> *idx, Head head, Stream stream) {
    // Validate the legacy environment setting before enqueueing any work.
    const unsigned bits = std::is_same_v<C, Nano> ? active_prefix() : C::prefix;
    columns<<<C::columns,tile,0,stream>>>(idx,head);
    normalize<<<1,tile,0,stream>>>(idx);
    if constexpr (std::is_same_v<C, Nano>) {
        if (bits == 1536) {
            encode<1536><<<C::size,tile,0,stream>>>(idx,head);
            return launch_status();
        }
    }
    encode<C::prefix><<<C::size,tile,0,stream>>>(idx,head);
    return launch_status();
}

template<unsigned Bits, bool ResetBad, unsigned N, bool Ordered, class Head, class C>
Error launch_split(const IndexFor<C> *idx, WorkspaceFor<C> *ws, Head head, const float *x, unsigned *bad,
                  float *values, unsigned *ids, float sigma, Stream stream) {
    static_assert(std::is_same_v<C, Nano> || Bits == C::prefix);
    static_assert(N >= 1 && N <= max_batch);
    constexpr float margin = 0.f; // greedy only
    prepare<Bits, ResetBad><<<N,tile,0,stream>>>(idx,ws,x,bad,sigma);
    scan<Bits,N><<<C::blocks,tile,0,stream>>>(idx,ws);
    if constexpr (Ordered) {
        threshold<true><<<dim3(C::probes, N),tile,0,stream>>>(ws->state,head,x,bad);
        filter_ordered<Bits><<<dim3(C::blocks, N),tile,0,stream>>>(idx,ws,margin);
        emit_ordered<<<N,tile,0,stream>>>(ws);
        rescore<true><<<dim3(partials, N),tile,0,stream>>>(ws->state,head,x,bad,values,ids);
        return launch_status();
    } else {
        for (unsigned m = 0; m < N; ++m) {
            const auto row = row_at<C::columns>(m, x, values, ids);
            auto *s = &ws->state[m];
            const auto *q = &ws->queries[m];
            threshold<<<C::probes,tile,0,stream>>>(s,head,row.hidden,bad);
            compact<<<C::blocks,tile,0,stream>>>(idx,s,q,margin);
            refine<Bits><<<64,tile,0,stream>>>(idx,s,q,margin);
            rescore<<<partials,tile,0,stream>>>(s,head,row.hidden,bad,row.values,row.ids);
            const auto status = launch_status();
            if (status != success) return status;
        }
        return success;
    }
}

template<unsigned N, bool ResetBad = true, class Head, class C, bool Ordered = false>
Error launch_batch(const IndexFor<C> *idx, WorkspaceFor<C> *s, Head head, const float *x, unsigned *bad,
                  float *values, unsigned *ids, float sigma, Stream stream) {
    if constexpr (std::is_same_v<C, Nano>) {
        if (active_prefix() == 1536)
            return launch_split<1536, ResetBad, N, Ordered>(idx,s,head,x,bad,values,ids,sigma,stream);
    }
    return launch_split<C::prefix, ResetBad, N, Ordered>(idx,s,head,x,bad,values,ids,sigma,stream);
}

// Live-slot dispatch also covers the last remaining row of a draining batch.
template<bool ResetBad = true, class Head, class C>
Error launch_ordered(unsigned n, const IndexFor<C> *idx, WorkspaceFor<C> *ws, Head head,
                     const float *x, unsigned *bad, float *values, unsigned *ids, float sigma, Stream stream) {
    const auto run = [&]<unsigned N>() {
        return launch_batch<N, ResetBad, Head, C, true>(idx,ws,head,x,bad,values,ids,sigma,stream);
    };
    static_assert(max_batch == 8);
    switch (n) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 3: return run.template operator()<3>();
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: throw std::invalid_argument("Ordered rotated head expects 1..8 live rows");
    }
}

template<bool ResetBad = true, class Head, class C>
Error launch(const IndexFor<C> *idx, WorkspaceFor<C> *s, Head head, const float *x, unsigned *bad,
                  float *values, unsigned *ids, float sigma, Stream stream) {
    return launch_batch<1, ResetBad>(idx,s,head,x,bad,values,ids,sigma,stream);
}

template<class Head, class C>
Error launch_pair(const IndexFor<C> *idx, WorkspaceFor<C> *s, Head head, const float *hidden, unsigned *bad,
                       float *values, unsigned *ids, float sigma, Stream stream) {
    return launch_batch<2>(idx,s,head,hidden,bad,values,ids,sigma,stream);
}

__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
#ifdef __HIPCC__
        v += __shfl_xor(v, offset, 32);
#else
        v += __shfl_xor_sync(0xffffffffU, v, offset);
#endif
    }
    return v;
}

// Generic scorer for tiled IU4 g64 weights ([K/16][N/16][n%16][(k%16)/2] + FP16 scales [N][K/64]).
// Fp16Act = true (default) rounds activations to saturated FP16 RNE matching dense_linear_iu4::to_f16_value
// so sigma calibration compares the sketch against the same activation arithmetic as the normal IU4 head.
// Set Fp16Act = false for FP32-activation scoring.
template<unsigned Width, unsigned Rows, bool Fp16Act = true>
struct TiledIu4Head {
    static_assert(Width >= 64U && Width % 64U == 0U && Rows % 16U == 0U);
    static constexpr bool fp16_activations = Fp16Act;
    const std::uint8_t *w;

    __device__ float weight(unsigned r, unsigned i) const {
        const auto *sc = reinterpret_cast<const std::uint16_t *>(w + std::size_t(Rows) * (Width / 2U));
        const std::uint8_t byte = w[tiled_iu4_byte_offset(r, i, Rows)];
        const float q = float(tiled_iu4_nibble(byte, i));
        const float s = f16_bits_to_f32(sc[std::size_t(r) * (Width / 64U) + (i / 64U)]);
        return q * s;
    }

    __device__ float score(const float *x, unsigned r, unsigned *bad) const {
        const unsigned lane = threadIdx.x & 31U;
        const auto *sc = reinterpret_cast<const std::uint16_t *>(w + std::size_t(Rows) * (Width / 2U));
        const auto *row_sc = sc + std::size_t(r) * (Width / 64U);
        float acc = 0.f;
        for (unsigned kt = lane; kt < Width / 16U; kt += 32U) {
            const std::size_t byte_off = (std::size_t(kt) * Rows + r) * 8U;
            const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t *>(w + byte_off);
            const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t *>(w + byte_off + 4U);
            const float *xk = x + kt * 16U;
            float dot = 0.f;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const unsigned nib = (w0 >> (j * 4U)) & 15U;
                const float ax = Fp16Act ? round_f16_act(xk[j]) : xk[j];
                dot = fmaf(float(int(nib ^ 8U) - 8), ax, dot);
            }
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const unsigned nib = (w1 >> (j * 4U)) & 15U;
                const float ax = Fp16Act ? round_f16_act(xk[8U + j]) : xk[8U + j];
                dot = fmaf(float(int(nib ^ 8U) - 8), ax, dot);
            }
            acc = fmaf(f16_bits_to_f32(row_sc[kt / 4U]), dot, acc);
        }
        const float v = warp_sum32(acc);
        if (!lane && !isfinite(v)) atomicExch(bad, 1U);
        return isfinite(v) ? v : -INFINITY;
    }
};

// Reduces packed per-row partials to token IDs using the shared mapped-status error contract.
template<int = 0>
__global__ void finalize_mapped_kernel(const float *values, const unsigned *ids,
                                       const unsigned *bad, int *out_ids, unsigned *status) {
    __shared__ Winner buf[tile];
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const float *row_vals = values + std::size_t(row) * partials;
    const unsigned *row_ids = ids + std::size_t(row) * partials;
    Winner w{-INFINITY, 0U};
    for (unsigned i = t; i < partials; i += tile)
        w = best(w, {row_vals[i], row_ids[i]});
    buf[t] = w;
    __syncthreads();
    for (unsigned h = tile / 2; h; h /= 2) {
        if (t < h) buf[t] = best(buf[t], buf[t + h]);
        __syncthreads();
    }
    if (!t) {
        const bool saw_bad = bad && *bad != 0U;
        const bool no_finite = !isfinite(buf[0].score);
        const unsigned st = (saw_bad ? 1U : 0U) | (no_finite ? 2U : 0U);
        out_ids[row] = st ? 0 : static_cast<int>(buf[0].id);
        if (st && status) {
            *status = st;
            __threadfence_system();
        }
    }
}

inline Error finalize_mapped(unsigned rows, const float *values, const unsigned *ids,
                             const unsigned *bad, int *out_ids, unsigned *status, Stream stream) {
    finalize_mapped_kernel<<<rows, tile, 0, stream>>>(values, ids, bad, out_ids, status);
    return launch_status();
}

} // namespace strix::core::screen_head_rot
#endif
