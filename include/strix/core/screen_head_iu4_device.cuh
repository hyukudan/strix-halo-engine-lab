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

template<unsigned W, unsigned Rows = vocab>
struct Index {
    static_assert(Rows == vocab || Rows == vocab / 2);
    static_assert(W == 3072 || W == 5632);
    Plane<prefix> first[Rows];
    Plane<W - prefix> last[Rows];
    Stats a[Rows], b[Rows];
    MatrixFor<W> weights;
    bool valid_scales[Rows / tile];
};

template<unsigned W, unsigned Rows = vocab>
struct Workspace {
    Query<prefix> p[max_rows];
    Query<W - prefix> q[max_rows];
    Entry pool[max_rows][Rows];
    double excluded[max_rows][Rows / tile];
    Winner partial[max_rows][Rows / tile];
    bool rejected[max_rows];
};

inline bool admits(unsigned rows, Options o) {
    return rows && rows <= max_rows && o.candidates && o.candidates <= o.survivors &&
           o.survivors <= tile && std::isfinite(o.margin) && o.margin >= 0;
}

namespace detail {
STRIX_IU4_HD inline bool before(double a, unsigned i, double b, unsigned j) {
    return a > b || (a == b && i < j);
}

// Only shared runs are padded. Pool offsets and comparator direction
// always use logical indices.
STRIX_IU4_HD constexpr unsigned slot(unsigned i) { return i + (i >> 5); }
struct Run {
    Entry entries[slot(tile)];
    STRIX_IU4_HD Entry &operator[](unsigned i) { return entries[slot(i)]; }
    STRIX_IU4_HD const Entry &operator[](unsigned i) const { return entries[slot(i)]; }
};

// One comparator per lane. Descending runs are reversed for the next merge.
STRIX_IU4_HD inline void compare(Run &run, unsigned lane, unsigned span, unsigned gap) {
    const unsigned i = lane + (lane & ~(gap - 1)), j = i + gap;
    const Entry a = run[i], b = run[j];
    if (before(b.rank, b.id, a.rank, a.id) != bool(i & span)) {
        run[i] = b;
        run[j] = a;
    }
}

STRIX_IU4_HD inline double maximum(double a, double b) { return a > b ? a : b; }

STRIX_IU4_HD inline Winner decide(const Run &run, const double *buf, double limit, Options o) {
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

// FP32 warp dot only. Half the rotated norm product bounds sum |w_j x_j|.
// As in iu4_screen::row_bounds, allow 4W roundings, FTZ and 2x overflow
// headroom, including the unscaled 32-element partial before scaling.
template<unsigned W>
STRIX_IU4_HD inline double fp32_error(Stats a, Stats b, Stats p, Stats q) {
    const double magnitude = 0.5 * (a.norm * p.norm + b.norm * q.norm);
    constexpr double limit = std::numeric_limits<float>::max() / 2.0;
    if (!(magnitude <= limit && 8.0 * 32 * (p.norm + q.norm) <= limit)) return -empty;
    return 4.0 * W * (magnitude * std::numeric_limits<float>::epsilon() +
                      16.0 * 65504 * std::numeric_limits<float>::min());
}

// All shortlisted IDs are rescored by the incumbent, including ties.
// Only the best lower bound versus omitted upper bounds matters here.
STRIX_IU4_HD inline bool full_mask(double floor, double excluded) {
    return !(floor > excluded && floor > empty && floor < -empty);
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

STRIX_IU4_HD inline bool finite_scale(std::uint16_t h) {
    return (h & 0x7c00u) != 0x7c00u;
}

inline constexpr float largest = std::numeric_limits<float>::max();
STRIX_IU4_HD inline bool finite_input(float v) {
    return v >= -largest && v <= largest;
}

STRIX_IU4_HD inline void rotate_pair(const float *x, double *v) {
    const double a = x[0], b = x[1];
    v[0] = a + b;
    v[1] = a - b;
}

STRIX_IU4_HD inline unsigned sign_word(const double *v) {
    unsigned word = 0;
    for (unsigned j = 0; j < 32; ++j) word |= unsigned(v[j] >= 0) << j;
    return word;
}

// Never tree-reduce these sums. Match project in increasing coordinate order.
STRIX_IU4_HD inline Stats ordered_stats(const double *v, unsigned n) {
    double sum = 0, squares = 0, error = 0;
    for (unsigned j = 0; j < n; ++j) {
        sum += ::fabs(v[j]);
        squares += v[j] * v[j];
    }
    const double mean = sum / n;
    for (unsigned j = 0; j < n; ++j) {
        const double delta = ::fabs(v[j]) - mean;
        error += delta * delta;
    }
    return {mean, ::sqrt(squares), ::sqrt(error)};
}

#if defined(__CUDACC__) || defined(__HIPCC__)
template<unsigned W, unsigned Rows>
__global__ void build(Index<W, Rows> *idx, MatrixFor<W> weights, bool guard) {
    const unsigned id = blockIdx.x * tile + threadIdx.x;
    if (!id) idx->weights = weights;
    const auto base = std::size_t(id) * W;
    bool bad = false;
    if (guard) {
        for (unsigned j = 0; j < W / 64; ++j)
            bad |= !finite_scale(weights.scales[base / 64 + j]);
        bad = __syncthreads_or(bad);
    }
    if (!threadIdx.x) idx->valid_scales[blockIdx.x] = guard && !bad;
    if (bad) {
        idx->first[id] = {};
        return;
    }
    idx->a[id] = project(weights, base, idx->first[id]);
    idx->b[id] = project(weights, base + prefix, idx->last[id]);
}

template<unsigned W, unsigned Rows>
__global__ void validate(const Index<W, Rows> *idx, Workspace<W, Rows> *s, const float *x, Winner *out, unsigned *mask) {
    const unsigned t = blockIdx.x, i = threadIdx.x;
    bool bad = false;
    for (unsigned j = i; j < (Rows / tile); j += tile) bad |= !idx->valid_scales[j];
    for (unsigned j = i; j < W; j += tile) bad |= !finite_input(x[t * W + j]);
    const bool reject = __syncthreads_or(bad);
    if (!i) {
        s->rejected[t] = reject;
        if (reject && mask) mask[1] = 1;
        else if (reject) out[t] = {empty, vocab, true};
    }
}

// Independent prefix and tail blocks stage H2 pairs cooperatively.
// Word packing overlaps the ordered statistics on read-only scratch.
template<unsigned W, unsigned Rows>
__global__ void prepare(Workspace<W, Rows> *s, const float *x, bool guard) {
    __shared__ double v[W - prefix > prefix ? W - prefix : prefix];
    const unsigned t = blockIdx.x, i = threadIdx.x;
    if (guard && s->rejected[t]) return;
    const bool last = blockIdx.y != 0;
    const unsigned n = last ? W - prefix : prefix;
    const float *src = x + t * W + (last ? prefix : 0);
    for (unsigned j = i * 2; j < n; j += tile * 2) rotate_pair(src + j, v + j);
    __syncthreads();
    if (i < n / 32) {
        auto *bits = last ? s->q[t].signs.bits : s->p[t].signs.bits;
        bits[i] = sign_word(v + i * 32);
    }
    if (i == tile - 1)
        (last ? s->q[t].stats : s->p[t].stats) = ordered_stats(v, n);
}

// Logical groups of 32 work on both wave sizes. Hold the two coalesced
// prefix words per lane across every query in this launch.
template<unsigned W, bool Mask, unsigned Rows>
__global__ void screen(const Index<W, Rows> *idx, Workspace<W, Rows> *s, unsigned rows, bool guard) {
    const unsigned id = (blockIdx.x * tile + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const auto lo = idx->first[id].bits[lane], hi = idx->first[id].bits[lane + 32];
    for (unsigned t = 0; t < rows; ++t) {
        if (guard && s->rejected[t]) continue;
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
            double b = upper(dot, a, p);
            if constexpr (Mask)
                b += fp32_error<W>(a, idx->b[id], p, s->q[t].stats);
            s->pool[t][id] = {id, estimate(dot, a, p),
                              b + 0.500000001 * idx->b[id].norm * s->q[t].stats.norm, b};
        }
    }
}

__device__ inline void sort_run(Run &run) {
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
template<unsigned W, unsigned Rows>
__global__ void select_runs(Workspace<W, Rows> *s, unsigned stride, bool guard) {
    __shared__ Run run;
    __shared__ double buf[tile];
    const unsigned i = threadIdx.x, t = blockIdx.y;
    if (guard && s->rejected[t]) return;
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

template<unsigned W, bool Mask, unsigned Rows>
__global__ void finish(const Index<W, Rows> *idx, Workspace<W, Rows> *s, const float *x,
                       Options o, Winner *out, bool guard, unsigned *mask) {
    __shared__ Run run;
    __shared__ double buf[tile];
    const unsigned t = blockIdx.x, i = threadIdx.x;
    if (guard && s->rejected[t]) return;
    double excluded = empty;
    for (unsigned j = i + 1; j < (Rows / tile); j += tile)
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
    if constexpr (Mask) {
        if (i < o.candidates) {
            mask[2 + e.id] = 1;
            buf[i] -= fp32_error<W>(idx->a[e.id], idx->b[e.id], s->p[t].stats, s->q[t].stats);
        }
        __syncthreads();
        if (!i) {
            double floor = empty;
            for (unsigned j = 0; j < o.candidates; ++j) floor = maximum(floor, buf[j]);
            mask[0] = o.candidates;
            mask[1] = full_mask(floor, limit);
        }
    } else if (!i) out[t] = decide(run, buf, limit, o);
}

template<unsigned W, bool Final, unsigned Rows>
__global__ void scan(const Index<W, Rows> *idx, Workspace<W, Rows> *s, const float *x,
                     bool greedy, Winner *out, bool guard) {
    const unsigned i = threadIdx.x, t = blockIdx.y;
    if (guard && s->rejected[t]) return;
    if (greedy && !out[t].exhaustive) return;
    __shared__ Winner buf[tile];
    Winner a{empty, 0, true};
    if constexpr (Final) {
        for (unsigned j = i; j < (Rows / tile); j += tile) {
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
// Pass guard=false to both calls only for trusted finite inputs. A guarded
// launch rejects unchecked indices. After stream completion, rejected rows
// have rejected[t] set and out[t].id == vocab in either mode.
// Compile with contraction disabled for the serial binary64 reference.
template<unsigned W, unsigned Rows>
[[nodiscard]] Error build_index(Index<W, Rows> *idx, MatrixFor<W> weights,
                                std::size_t code_bytes, std::size_t scale_count, Stream stream,
                                bool guard = true) {
    if (!idx || !weights.codes || !weights.scales || code_bytes != Rows * (W / 2) ||
        scale_count != Rows * (W / 64)) return invalid;
    detail::build<<<(Rows / tile), tile, 0, stream>>>(idx, weights, guard);
    return launch_status();
}

// One exclusive workspace per in-flight batch. Finite contiguous [rows,W]
// input, [rows] raw greedy outputs. No allocation, host readback or sync.
// Mask mode takes a zeroed [vocab+2] iu4_screen mask and leaves scoring
// to the FP32 incumbent. Validation failure must force every row through.
template<unsigned W, bool Mask = false, unsigned Rows = vocab>
[[nodiscard]] Error launch(const Index<W, Rows> *idx, Workspace<W, Rows> *s, const float *x,
                           unsigned rows, Winner *out, Stream stream, Options o = {},
                           bool guard = true, unsigned *mask = nullptr) {
    if (!idx || !s || !x || !admits(rows, o)) return invalid;
    if constexpr (Mask) {
        if (Rows != vocab || !mask || rows != 1 || !guard || !o.greedy || o.margin != 0) return invalid;
    } else if (!out) return invalid;
    if (guard) {
        detail::validate<<<rows, tile, 0, stream>>>(idx, s, x, out, Mask ? mask : nullptr);
        if (auto err = launch_status(); err != success) return err;
    }
    if (o.greedy) {
        detail::prepare<<<dim3(rows, 2), tile, 0, stream>>>(s, x, guard);
        if (auto err = launch_status(); err != success) return err;
        detail::screen<W, Mask><<<(Rows / tile) * 32, tile, 0, stream>>>(idx, s, rows, guard);
        if (auto err = launch_status(); err != success) return err;
        for (unsigned stride = 0; stride < (Rows / tile); stride = stride ? stride * 2 : 1) {
            const dim3 grid(stride ? (Rows / tile) / (2 * stride) : (Rows / tile), rows);
            detail::select_runs<<<grid, tile, 0, stream>>>(s, stride, guard);
            if (auto err = launch_status(); err != success) return err;
        }
        detail::finish<W, Mask><<<rows, tile, 0, stream>>>(idx, s, x, o, out, guard, mask);
        if (auto err = launch_status(); err != success) return err;
    }
    if constexpr (Mask) return success;
    detail::scan<W, false><<<dim3((Rows / tile), rows), tile, 0, stream>>>(idx, s, x, o.greedy, out, guard);
    if (auto err = launch_status(); err != success) return err;
    detail::scan<W, true><<<dim3(1, rows), tile, 0, stream>>>(idx, s, x, o.greedy, out, guard);
    return launch_status();
}
#endif
} // namespace strix::core::screen_head_iu4::device
#undef STRIX_IU4_HD
