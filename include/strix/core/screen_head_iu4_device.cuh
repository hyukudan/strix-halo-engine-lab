#pragma once
#include "strix/core/screen_head_iu4.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_IU4_HD __host__ __device__
#else
#define STRIX_IU4_HD
#endif

namespace strix::core::screen_head_iu4::device {
inline constexpr unsigned vocab = 262144, tile = 256, blocks = vocab / tile;
inline constexpr double empty = -std::numeric_limits<double>::infinity();

struct Winner {
    double score;
    unsigned id;
    bool exhaustive;
};

template<unsigned W>
struct Index {
    static_assert(W == 3072 || W == 5632);
    Plane<prefix> first[vocab];
    Plane<W - prefix> last[vocab];
    Stats a[vocab], b[vocab];
    MatrixFor<W> weights;
};

template<unsigned W>
struct Workspace {
    Query<prefix> p[max_rows];
    Query<W - prefix> q[max_rows];
    Entry pool[max_rows][vocab];
    double excluded[max_rows][blocks];
    Winner partial[max_rows][blocks];
};

inline bool admits(unsigned rows, Options o) {
    return rows && rows <= max_rows && o.candidates && o.candidates <= o.survivors &&
           o.survivors <= tile && std::isfinite(o.margin) && o.margin >= 0;
}

namespace detail {
STRIX_IU4_HD inline bool before(double a, unsigned i, double b, unsigned j) {
    return a > b || (a == b && i < j);
}

// One comparator per lane. Descending runs are reversed for the next merge.
STRIX_IU4_HD inline void compare(Entry *run, unsigned lane, unsigned span, unsigned gap) {
    const unsigned i = lane + (lane & ~(gap - 1)), j = i + gap;
    const Entry a = run[i], b = run[j];
    if (before(b.rank, b.id, a.rank, a.id) != bool(i & span)) {
        run[i] = b;
        run[j] = a;
    }
}

STRIX_IU4_HD inline double maximum(double a, double b) { return a > b ? a : b; }

STRIX_IU4_HD inline Winner decide(const Entry *run, const double *buf, double limit, Options o) {
    Winner best{empty, 0, false};
    double second = empty;
    for (unsigned j = 0; j < o.candidates; ++j) {
        if (before(buf[j], run[j].id, best.score, best.id)) {
            second = best.score;
            best = {buf[j], run[j].id, false};
        } else second = maximum(second, buf[j]);
    }
    best.exhaustive = needs_scan(true, best.score, second, limit, o.margin);
    return best;
}

struct Hidden {
    const float *x;
    STRIX_IU4_HD double operator()(std::size_t i) const { return x[i]; }
};

// Two passes avoid a per-thread magnitude array. As in the host index,
// operands must be finite and compilation must preserve IEEE arithmetic.
template<unsigned N, class Read>
STRIX_IU4_HD inline Stats project(Read read, std::size_t base, Plane<N> &plane) {
    double mean = 0, squares = 0, error = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned k = 0; k < N / 32; ++k) {
            unsigned word = 0;
            for (unsigned i = 0; i < 32; i += 2) {
                const auto j = base + k * 32 + i;
                const double a = read(j), b = read(j + 1);
                for (unsigned d = 0; d < 2; ++d) {
                    const double v = d ? a - b : a + b;
                    const double mag = v < 0 ? -v : v;
                    if (!pass) {
                        word |= unsigned(v >= 0) << (i + d);
                        mean += mag;
                        squares += v * v;
                    } else {
                        error += (mag - mean) * (mag - mean);
                    }
                }
            }
            if (!pass) plane.bits[k] = word;
        }
        if (!pass) mean /= N;
    }
    return {mean, ::sqrt(squares), ::sqrt(error)};
}

#if defined(__CUDACC__) || defined(__HIPCC__)
template<unsigned W>
__global__ void build(Index<W> *idx, MatrixFor<W> weights) {
    const unsigned id = blockIdx.x * tile + threadIdx.x;
    if (!id) idx->weights = weights;
    const auto base = std::size_t(id) * W;
    idx->a[id] = project(weights, base, idx->first[id]);
    idx->b[id] = project(weights, base + prefix, idx->last[id]);
}

template<unsigned W>
__global__ void prepare(Workspace<W> *s, const float *x) {
    const unsigned t = blockIdx.x;
    if (threadIdx.x == 0) s->p[t].stats = project(Hidden{x}, t * W, s->p[t].signs);
    else s->q[t].stats = project(Hidden{x}, t * W + prefix, s->q[t].signs);
}

// Logical groups of 32 work on both wave sizes. Hold the two coalesced
// prefix words per lane across every query in this launch.
template<unsigned W>
__global__ void screen(const Index<W> *idx, Workspace<W> *s, unsigned rows) {
    const unsigned id = (blockIdx.x * tile + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const auto lo = idx->first[id].bits[lane], hi = idx->first[id].bits[lane + 32];
    for (unsigned t = 0; t < rows; ++t) {
        const auto *bits = s->p[t].signs.bits;
        int n = __popc(lo ^ bits[lane]) + __popc(hi ^ bits[lane + 32]);
        for (int d = 16; d; d /= 2) {
#if defined(__HIPCC__)
            n += __shfl_down(n, d, 32);
#else
            n += __shfl_down_sync(0xffffffffU, n, d, 32);
#endif
        }
        if (!lane) {
            const int dot = int(prefix) - 2 * n;
            const Stats a = idx->a[id], p = s->p[t].stats;
            const double b = upper(dot, a, p);
            s->pool[t][id] = {id, estimate(dot, a, p),
                              b + 0.500000001 * idx->b[id].norm * s->q[t].stats.norm, b};
        }
    }
}

__device__ inline void sort_run(Entry *run) {
    for (unsigned span = 2; span <= tile; span *= 2)
        for (unsigned gap = span / 2; gap; gap /= 2) {
            if (threadIdx.x < tile / 2) compare(run, threadIdx.x, span, gap);
            __syncthreads();
        }
}

__device__ inline double reduce_max(double *buf, double value) {
    const unsigned i = threadIdx.x;
    buf[i] = value;
    __syncthreads();
    for (unsigned d = tile / 2; d; d /= 2) {
        if (i < d) buf[i] = maximum(buf[i], buf[i + d]);
        __syncthreads();
    }
    return buf[0];
}

// Keep the best tile at each subtree root. Each right child is retired
// exactly once and owns the certificate for the entries discarded there.
template<unsigned W>
__global__ void select_runs(Workspace<W> *s, unsigned stride) {
    __shared__ Entry run[tile];
    __shared__ double buf[tile];
    const unsigned i = threadIdx.x, t = blockIdx.y;
    const unsigned root = stride ? blockIdx.x * 2 * stride : blockIdx.x;
    Entry *base = s->pool[t] + root * tile;
    Entry a = base[i];
    if (stride) {
        const Entry b = base[stride * tile + tile - 1 - i];
        const bool keep = before(a.rank, a.id, b.rank, b.id);
        const double bound = reduce_max(buf, keep ? b.bound : a.bound);
        if (!i) s->excluded[t][root + stride] = bound;
        if (!keep) a = b;
    }
    run[i] = a;
    __syncthreads();
    if (!stride) sort_run(run);
    else {
        for (unsigned gap = tile / 2; gap; gap /= 2) {
            if (i < tile / 2) compare(run, i, tile, gap);
            __syncthreads();
        }
    }
    base[i] = run[i];
}

template<unsigned W>
__global__ void finish(const Index<W> *idx, Workspace<W> *s, const float *x,
                       Options o, Winner *out) {
    __shared__ Entry run[tile];
    __shared__ double buf[tile];
    const unsigned t = blockIdx.x, i = threadIdx.x;
    double excluded = empty;
    for (unsigned j = i + 1; j < blocks; j += tile)
        excluded = maximum(excluded, s->excluded[t][j]);
    Entry e = s->pool[t][i];
    if (i < o.survivors) refine(e, idx->last[e.id], idx->b[e.id], s->q[t]);
    else {
        excluded = maximum(excluded, e.bound);
        e.rank = empty;
    }
    run[i] = e;
    __syncthreads();
    sort_run(run);
    e = run[i];
    s->pool[t][i] = e;
    if (i >= o.candidates && i < o.survivors) excluded = maximum(excluded, e.bound);
    const double limit = reduce_max(buf, excluded);
    __syncthreads();
    buf[i] = i < o.candidates ? idx->weights.score(e.id, x + t * W) : empty;
    __syncthreads();
    if (!i) out[t] = decide(run, buf, limit, o);
}

template<unsigned W, bool Final>
__global__ void scan(const Index<W> *idx, Workspace<W> *s, const float *x,
                     bool greedy, Winner *out) {
    const unsigned i = threadIdx.x, t = blockIdx.y;
    if (greedy && !out[t].exhaustive) return;
    __shared__ Winner buf[tile];
    Winner a{empty, 0, true};
    if constexpr (Final) {
        for (unsigned j = i; j < blocks; j += tile) {
            const Winner b = s->partial[t][j];
            if (before(b.score, b.id, a.score, a.id)) a = b;
        }
    } else {
        const unsigned id = blockIdx.x * tile + i;
        a = {idx->weights.score(id, x + t * W), id, true};
    }
    buf[i] = a;
    __syncthreads();
    for (unsigned d = tile / 2; d; d /= 2) {
        if (i < d) {
            const Winner b = buf[i + d];
            if (before(b.score, b.id, a.score, a.id)) buf[i] = a = b;
        }
        __syncthreads();
    }
    if (!i) {
        if constexpr (Final) out[t] = a;
        else s->partial[t][blockIdx.x] = a;
    }
}
#endif
} // namespace detail

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__HIPCC__)
using Stream = hipStream_t;
using Error = hipError_t;
inline constexpr Error invalid = hipErrorInvalidValue, success = hipSuccess;
inline Error launch_status() { return hipGetLastError(); }
#else
using Stream = cudaStream_t;
using Error = cudaError_t;
inline constexpr Error invalid = cudaErrorInvalidValue, success = cudaSuccess;
inline Error launch_status() { return cudaGetLastError(); }
#endif

// Caller owns all device storage. Build once from immutable finite G64
// planes, then order launches after build and retain both planes and index.
// Compile with contraction disabled for the serial binary64 reference.
template<unsigned W>
[[nodiscard]] Error build_index(Index<W> *idx, MatrixFor<W> weights,
                                std::size_t code_bytes, std::size_t scale_count, Stream stream) {
    if (!idx || !weights.codes || !weights.scales || code_bytes != vocab * (W / 2) ||
        scale_count != vocab * (W / 64)) return invalid;
    detail::build<<<blocks, tile, 0, stream>>>(idx, weights);
    return launch_status();
}

// One exclusive workspace per in-flight batch. Finite contiguous [rows,W]
// input, [rows] raw greedy outputs. No allocation, host readback or sync.
template<unsigned W>
[[nodiscard]] Error launch(const Index<W> *idx, Workspace<W> *s, const float *x,
                           unsigned rows, Winner *out, Stream stream, Options o = {}) {
    if (!idx || !s || !x || !out || !admits(rows, o)) return invalid;
    if (o.greedy) {
        detail::prepare<<<rows, 2, 0, stream>>>(s, x);
        if (auto err = launch_status(); err != success) return err;
        detail::screen<<<blocks * 32, tile, 0, stream>>>(idx, s, rows);
        if (auto err = launch_status(); err != success) return err;
        for (unsigned stride = 0; stride < blocks; stride = stride ? stride * 2 : 1) {
            const dim3 grid(stride ? blocks / (2 * stride) : blocks, rows);
            detail::select_runs<<<grid, tile, 0, stream>>>(s, stride);
            if (auto err = launch_status(); err != success) return err;
        }
        detail::finish<<<rows, tile, 0, stream>>>(idx, s, x, o, out);
        if (auto err = launch_status(); err != success) return err;
    }
    detail::scan<W, false><<<dim3(blocks, rows), tile, 0, stream>>>(idx, s, x, o.greedy, out);
    if (auto err = launch_status(); err != success) return err;
    detail::scan<W, true><<<dim3(1, rows), tile, 0, stream>>>(idx, s, x, o.greedy, out);
    return launch_status();
}
#endif
} // namespace strix::core::screen_head_iu4::device
#undef STRIX_IU4_HD
