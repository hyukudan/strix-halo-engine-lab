#pragma once
#include "moe_microscaled_high_even.cuh"
#include <mma.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <stdexcept>

namespace strix::cuda_core::high_even {
// Device counting sort. The permutation maps grouped rows to original
// assignment indices. Scatter before combining so atomic order is immaterial.
struct Groups {
    unsigned rows, fanout, experts;
    const unsigned *ids;
    const float *coefficients;
    unsigned *cursor, *offset, *order; // experts, experts+1, rows*fanout
};

template <bool Scatter> static __global__ void bucket(Groups g, unsigned *error) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.rows * g.fanout)
        return;
    unsigned e = g.ids[i];
    if (e >= g.experts) {
        atomicOr(error, 2u);
        return;
    }
    unsigned p = atomicAdd(g.cursor + e, 1u);
    if constexpr (Scatter)
        g.order[p] = i;
}

static __global__ void prefix(Groups g) {
    unsigned sum = 0;
    for (unsigned e = 0; e < g.experts; ++e) {
        unsigned n = g.cursor[e];
        g.cursor[e] = g.offset[e] = sum;
        sum += n;
    }
    g.offset[g.experts] = sum;
}

static __global__ void combine(Groups g, const float *src, float *dst, unsigned width) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(g.rows) * width)
        return;
    float sum = 0;
    for (unsigned j = 0; j < g.fanout; ++j) {
        size_t a = i / width * g.fanout + j;
        if (g.ids[a] < g.experts)
            sum = fmaf(g.coefficients[a], src[a * width + i % width], sum);
    }
    dst[i] = sum;
}

// One warp shares a decoded tile across 16 assignments. First projection
// gathers token rows, second scatters back to token-major top-k order.
template <int K, bool First, bool Dense, class Bank>
static __global__ void grouped_mm(Bank bank, Groups g, const float *x, float *y) {
    namespace wm = nvcuda::wmma;
    using B = __nv_bfloat16;
    __shared__ __align__(32) B a[256], b[256];
    __shared__ __align__(32) float c[256];
    const unsigned lane = threadIdx.x, e = blockIdx.y;
    const unsigned start = Dense ? 0 : g.offset[e];
    const unsigned end = Dense ? g.rows : g.offset[e + 1];
    if (start + blockIdx.z * 16 >= end)
        return;
    const auto w = bank.template plane<First>(e);
    for (unsigned r = start + blockIdx.z * 16; r < end; r += gridDim.z * 16) {
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.f);
        for (int k = 0; k < K; k += 16) {
            for (unsigned i = lane; i < 128; i += 32) {
                unsigned row = r + i / 8, col = 2 * (i % 8);
                unsigned token = row;
                if constexpr (First && !Dense)
                    if (row < end)
                        token = g.order[row] / g.fanout;
                size_t p = size_t(token) * K + k + col;
                a[2 * i] = B(row < end ? x[p] : 0.f);
                a[2 * i + 1] = B(row < end ? x[p + 1] : 0.f);
                auto v = pair<K>(w, blockIdx.x * 16 + i / 8, k + col);
                b[2 * i] = B(v.x);
                b[2 * i + 1] = B(v.y);
            }
            __syncwarp();
            wm::fragment<wm::matrix_a, 16, 16, 16, B, wm::row_major> fa;
            wm::fragment<wm::matrix_b, 16, 16, 16, B, wm::col_major> fb;
            wm::load_matrix_sync(fa, a, 16);
            wm::load_matrix_sync(fb, b, 16);
            wm::mma_sync(acc, fa, fb, acc);
            __syncwarp();
        }
        wm::store_matrix_sync(c, acc, 16, wm::mem_row_major);
        __syncwarp();
        for (unsigned i = lane; i < 256; i += 32) {
            unsigned row = r + i / 16;
            if (row < end) {
                if constexpr (!First && !Dense)
                    row = g.order[row];
                y[size_t(row) * gridDim.x * 16 + blockIdx.x * 16 + i % 16] = c[i];
            }
        }
        __syncwarp();
    }
}

template <class Activation>
static __global__ void activate(const float *pair_rows, float *act, unsigned width, const unsigned *end) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(*end) * width)
        return;
    size_t p = i + i / width * width;
    act[i] = Activation::apply(pair_rows[p], pair_rows[p + width]);
}

static __global__ void check_finite(const float *x, size_t n, unsigned *error) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i]))
        atomicOr(error, 1u);
}

inline void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

inline unsigned blocks(size_t n) {
    if (!n || n > size_t(INT_MAX) * 256)
        throw std::invalid_argument("invalid CUDA extent");
    return unsigned((n + 255) / 256);
}

// Source may be an unaligned pinned file slice or device buffer. Keep it
// alive through stream completion. Destination capacity includes padding.
struct Arena {
    unsigned char *next;
    size_t left;
    unsigned char *stage(const void *src, size_t bytes, cudaStream_t stream) {
        size_t pad = (16 - (uintptr_t(next) & 15)) & 15;
        if (!src || !next || !bytes || pad > left || bytes > left - pad)
            throw std::invalid_argument("invalid NVFP4 landing span");
        auto *dst = next + pad;
        checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
        next = dst + bytes;
        left -= bytes + pad;
        return dst;
    }
};

struct Dense {
    const unsigned char *codes, *scales;
    float secondary;
    template <bool> __device__ Dense plane(unsigned) const { return *this; }
};

// Check the selected image once when opening a session, outside capture.
inline void admit_bf16() {
    int device, major;
    checked(cudaGetDevice(&device));
    checked(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    cudaFuncAttributes image{};
    checked(cudaFuncGetAttributes(&image, check_finite));
    if (major < 8 || image.binaryVersion < 80)
        throw std::runtime_error("high-even BF16 WMMA requires an SM80+ device and image");
}

template <int K> void dense(Dense w, unsigned rows, unsigned outputs, const float *x, float *y, cudaStream_t s) {
    static_assert(K > 0 && K % 128 == 0);
    if (!rows || rows > INT_MAX || !outputs || outputs % 128 || outputs > INT_MAX / K || !x || !y || !w.codes ||
        !w.scales || ((uintptr_t(w.codes) | uintptr_t(w.scales)) & 15) || !(w.secondary > 0 && w.secondary <= FLT_MAX))
        throw std::invalid_argument("invalid high-even dense projection");
    Groups g{};
    g.rows = rows;
    grouped_mm<K, true, true><<<dim3(outputs / 16, 1, std::min(65535u, (rows + 15) / 16)), 32, 0, s>>>(w, g, x, y);
    checked(cudaGetLastError());
}

struct Scratch {
    size_t assignments;
    float *pair_rows, *act, *down; // per assignment: 2*inter, inter, hidden
};

template <class Activation, class Bank>
void grouped(Bank w, Groups g, Scratch tmp, const float *x, float *y, unsigned *error, cudaStream_t s) {
    constexpr unsigned h = Bank::hidden, m = Bank::inter;
    size_t n = size_t(g.rows) * g.fanout;
    if (!n || n > INT_MAX || n > tmp.assignments || !g.experts || g.experts > 65535 || !g.ids || !g.coefficients ||
        !g.cursor || !g.offset || !g.order || !tmp.pair_rows || !tmp.act || !tmp.down || !x || !y || !error)
        throw std::invalid_argument("invalid grouped high-even projection");
    unsigned activation_blocks = blocks(n * m);
    unsigned output_blocks = blocks(size_t(g.rows) * h);
    checked(cudaMemsetAsync(g.cursor, 0, sizeof(unsigned) * g.experts, s));
    bucket<false><<<blocks(n), 256, 0, s>>>(g, error);
    checked(cudaGetLastError());
    prefix<<<1, 1, 0, s>>>(g);
    checked(cudaGetLastError());
    bucket<true><<<blocks(n), 256, 0, s>>>(g, error);
    checked(cudaGetLastError());
    unsigned z = std::min(65535u, 1u + unsigned(n / g.experts / 16));
    grouped_mm<h, true, false><<<dim3(2 * m / 16, g.experts, z), 32, 0, s>>>(w, g, x, tmp.pair_rows);
    checked(cudaGetLastError());
    activate<Activation><<<activation_blocks, 256, 0, s>>>(tmp.pair_rows, tmp.act, m, g.offset + g.experts);
    checked(cudaGetLastError());
    grouped_mm<m, false, false><<<dim3(h / 16, g.experts, z), 32, 0, s>>>(w, g, tmp.act, tmp.down);
    checked(cudaGetLastError());
    combine<<<output_blocks, 256, 0, s>>>(g, tmp.down, y, h);
    checked(cudaGetLastError());
}
} // namespace strix::cuda_core::high_even
