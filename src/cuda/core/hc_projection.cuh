#pragma once

// Shared CUDA body of the packed four-stream HC pre site whose mixes are blocked dots of the normalized row:
// core::hc::NormalizedProjection<Lanes, Block, Blocks> (src/core/hc_core.hpp) produces z[mixes], then
// core::hc::mix_final_packed<Form> (R6) and the collapse core::hc::packed_dot. One kernel family for every CUDA
// engine with that HC form; the engine declares the Projection, the Form (its arithmetic: exp / sigmoid / rstd)
// and the eps values. Callers compile with --fmad=false -ftz=false -prec-div=true -prec-sqrt=true.
//
// Schedule (values of NormalizedProjection::project_row + mix_final_packed + packed_dot, only the order of work
// across threads differs): grid (mixes, rows) x Lanes threads. Block (o, r) runs the squares chains and their
// tree (every block of the row computes the same rr), stages the normalized row and fn row o through shared
// memory W columns of every block at a time, and thread j < Blocks continues the ascending fmaf chain of block j
// from +0 (= block_dot); the tree of the Blocks partials (= tree<Blocks>) is z[r][o]. The last block of row r
// to arrive runs the R6 finish on lane 0, writes the mix row, resets the row's arrival counter and collapses.
// Every step below is a __host__ __device__ function: the host test (tests/hc_projection_schedule_tests.cpp)
// replays the same steps thread by thread between the barriers and compares with the scalar oracle.

#include "core/hc_core.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRIX_HCP_HD __host__ __device__
#else
#define STRIX_HCP_HD
#endif

namespace strix::cuda::hc {

namespace core_hc = ::strix::core::hc;

template <class P, unsigned W>
struct ProjectionShared {
    float s[P::lanes];             // squares lanes, then the Blocks partials
    float f[P::blocks][W + 1];     // normalized row, W columns of every block (stride W + 1: no bank conflicts)
    float w[P::blocks][W + 1];     // fn row o, same columns
    float m[24];                   // R6 mix row (pre, post, comb)
    unsigned last;                 // this block is the last arrival of its row
};

template <class P, class Form, unsigned W = 64>
struct PackedProjection {
    static_assert(Form::streams == 4 && Form::mixes == 24 && Form::input == core_hc::PackedInput::projected,
                  "packed four-stream R6 form over a projected input");
    static_assert(P::blocks <= P::lanes && P::block % W == 0 && Form::mixes <= P::lanes, "one block chain per thread");
    using Shared = ProjectionShared<P, W>;
    using Math = typename Form::Arithmetic;
    static constexpr unsigned lanes = P::lanes, mixes = Form::mixes, hidden = P::columns / Form::streams;

    // Lane l's squares chain (NormalizedProjection::lane_squares).
    STRIX_HCP_HD static void squares(Shared& sh, const float* x, unsigned l) { sh.s[l] = P::lane_squares(x, l); }
    // One level of the pairwise tree over sh.s (tree<Count>: p[i] = p[i] + p[i + h]).
    STRIX_HCP_HD static void tree_level(Shared& sh, unsigned l, unsigned h) {
        if (l < h) sh.s[l] = sh.s[l] + sh.s[l + h];
    }
    STRIX_HCP_HD static float rstd(const Shared& sh, float norm_eps) { return P::template rstd<Math>(sh.s[0], norm_eps); }
    // Stage columns [c, c + W) of every block: f = normalized(x, rr) and the fn row w.
    STRIX_HCP_HD static void stage(Shared& sh, const float* x, const float* w, float rr, unsigned c, unsigned l) {
        for (unsigned e = l; e < P::blocks * W; e += lanes) {
            const unsigned j = e / W, i = e % W;
            const std::size_t g = static_cast<std::size_t>(j) * P::block + c + i;
            sh.f[j][i] = P::normalized(x[g], rr);
            sh.w[j][i] = w[g];
        }
    }
    // Thread l < Blocks continues block l's ascending chain over the staged columns.
    STRIX_HCP_HD static float chain(const Shared& sh, unsigned l, float acc) {
        if (l < P::blocks) {
#if defined(__CUDA_ARCH__)
#pragma unroll 16
#endif
            for (unsigned i = 0; i < W; ++i) acc = core_hc::projection_fma(sh.f[l][i], sh.w[l][i], acc);
        }
        return acc;
    }
    STRIX_HCP_HD static void partial(Shared& sh, unsigned l, float acc) {
        if (l < P::blocks) sh.s[l] = acc;
    }
    STRIX_HCP_HD static void finish(float* m, const float* z, const float* scale, const float* base, float eps) {
        core_hc::mix_final_packed<Form>(z, scale, base, eps, m);
    }
    STRIX_HCP_HD static float collapse(const float* m, const float* x, unsigned d) {
        return core_hc::packed_dot(m, x, d, hidden);
    }
};

#if defined(__CUDACC__)
// x [rows][columns] stream rows; fn [mixes][columns]; z [rows][mixes] scratch; mix [rows][mixes];
// collapsed [rows][hidden]; f [rows][columns] the normalized rows or null; arrivals [rows] zero at the first
// launch (each row's last block resets its counter, so a stream reuses the array without a memset).
struct ProjectionArgs {
    const float* x;
    const float* fn;
    const float* scale;
    const float* base;
    float eps;       // pre / comb eps (hc_eps)
    float norm_eps;  // RMS eps of the row normalization
    float* f;
    float* z;
    float* mix;
    float* collapsed;
    unsigned* arrivals;
};

template <class P, class Form, unsigned W>
__global__ __launch_bounds__(P::lanes) void packed_projection_kernel(ProjectionArgs a) {
    using K = PackedProjection<P, Form, W>;
    __shared__ typename K::Shared sh;
    const unsigned o = blockIdx.x, r = blockIdx.y, l = threadIdx.x;
    const float* x = a.x + static_cast<std::size_t>(r) * P::columns;
    K::squares(sh, x, l);
    __syncthreads();
    for (unsigned h = P::lanes / 2; h > 0; h >>= 1U) {
        K::tree_level(sh, l, h);
        __syncthreads();
    }
    const float rr = K::rstd(sh, a.norm_eps);
    if (a.f != nullptr && o == 0)
        for (unsigned i = l; i < P::columns; i += P::lanes)
            a.f[static_cast<std::size_t>(r) * P::columns + i] = P::normalized(x[i], rr);
    const float* w = a.fn + static_cast<std::size_t>(o) * P::columns;
    float acc = 0.0F;
    for (unsigned c = 0; c < P::block; c += W) {
        __syncthreads();  // the previous columns are consumed (and every lane has read rr)
        K::stage(sh, x, w, rr, c, l);
        __syncthreads();
        acc = K::chain(sh, l, acc);
    }
    __syncthreads();
    K::partial(sh, l, acc);
    __syncthreads();
    for (unsigned h = P::blocks / 2; h > 0; h >>= 1U) {
        K::tree_level(sh, l, h);
        __syncthreads();
    }
    if (l == 0) {
        a.z[static_cast<std::size_t>(r) * K::mixes + o] = sh.s[0];
        __threadfence();
        sh.last = atomicAdd(a.arrivals + r, 1U) == K::mixes - 1U ? 1U : 0U;
    }
    __syncthreads();
    if (sh.last == 0U) return;
    if (l == 0) {
        __threadfence();
        float z[K::mixes];
        for (unsigned k = 0; k < K::mixes; ++k) z[k] = __ldcg(a.z + static_cast<std::size_t>(r) * K::mixes + k);
        K::finish(sh.m, z, a.scale, a.base, a.eps);
        for (unsigned k = 0; k < K::mixes; ++k) a.mix[static_cast<std::size_t>(r) * K::mixes + k] = sh.m[k];
        a.arrivals[r] = 0U;
    }
    __syncthreads();
    for (unsigned d = l; d < K::hidden; d += P::lanes)
        a.collapsed[static_cast<std::size_t>(r) * K::hidden + d] = K::collapse(sh.m, x, d);
}

template <class P, class Form, unsigned W = 64>
inline cudaError_t enqueue_packed_projection(const ProjectionArgs& a, unsigned rows, cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    if (rows > 65535U || a.x == nullptr || a.fn == nullptr || a.z == nullptr || a.mix == nullptr ||
        a.collapsed == nullptr || a.arrivals == nullptr)
        return cudaErrorInvalidValue;
    packed_projection_kernel<P, Form, W><<<dim3(Form::mixes, rows), P::lanes, 0, stream>>>(a);
    return cudaGetLastError();
}
#endif

}  // namespace strix::cuda::hc

#undef STRIX_HCP_HD
