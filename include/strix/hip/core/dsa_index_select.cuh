#pragma once

#include <cmath>
#include <cstddef>
#include "strix/hip/arch.hpp"
#include "strix/hip/core/dsa_select_rows.cuh"
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/core/index_score_fragment.cuh"
#define STRIX_DSA_HD __host__ __device__
#else
#define STRIX_DSA_HD
#endif
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::hip::core::dsa {
namespace sf = strix::weight::scalar_float;
inline constexpr unsigned dim = 128, top = 2048;
static_assert(top == rows::k);

// Only the sparse prefix fitting the single-pass selector's register cache.
constexpr unsigned cached_select_rows(unsigned base, unsigned count, unsigned ld) {
    if (base < top || base >= rows::limit || base > ld || count > ld - base) return 0;
    const unsigned room = rows::limit - base;
    return count < room ? count : room;
}

inline constexpr unsigned score_budget = 256U * 1024 * 1024;
constexpr unsigned score_rows(unsigned rows, unsigned ld) {
    const unsigned limit = ld ? score_budget / sizeof(float) / ld : 0;
    return rows < limit ? rows : limit;
}

// Allocation in floats for a chunk of at most rows queries.
constexpr size_t score_elements(unsigned rows, unsigned ld) {
    return size_t(score_rows(rows, ld)) * ld;
}

constexpr unsigned dense_rows(unsigned base, unsigned rows) {
    return base >= top ? 0 : (rows < top - base ? rows : top - base);
}

template<unsigned IndexHeads>
STRIX_DSA_HD inline float accumulate(float total, float dot, float weight) {
    static_assert(IndexHeads == 4 || IndexHeads == 8);
    constexpr float scale = IndexHeads == 4 ? 0.04419417382415922f : 0.03125f;
    return fmaf(fmaxf(dot, 0.f), weight * scale, total);
}

// Scalar oracle with already half-rounded query values.
template<unsigned H>
inline float score_cpu(const float *q, const float *weights, const std::uint8_t *key, float scale) {
    float sum = 0;
    for (unsigned h = 0; h < H; ++h) {
        float dot = 0;
        for (unsigned j = 0; j < dim; ++j)
            dot = fmaf(q[h * dim + j], sf::e4m3(key[j]), dot);
        sum = accumulate<H>(sum, dot, weights[h]);
    }
    return sum * scale;
}

// Finite scores. Fold signed zeros so ties always favor the earlier key.
STRIX_DSA_HD inline unsigned ordered(float score) {
    const unsigned bits = score == 0.f ? 0U : sf::f2u(score);
    return bits ^ ((bits >> 31) ? ~0U : 0x80000000U);
}

namespace detail {
struct Workspace {
    unsigned hist[4096], waves[8], prefix, need;
};

STRIX_DSA_HD inline void barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

// Inclusive scan across eight wave32s. Host instantiation is a one-worker oracle.
STRIX_DSA_HD inline unsigned scan(unsigned x, Workspace &s, unsigned &total) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned prior = __shfl_up(x, d, 32);
        if (lane >= d) x += prior;
    }
    if (lane == 31) s.waves[wave] = x;
    barrier();
    total = 0;
    for (unsigned w = 0; w < 8; ++w) {
        if (w < wave) x += s.waves[w];
        total += s.waves[w];
    }
    barrier();
#else
    (void)s;
    total = x;
#endif
    return x;
}

// One block per causal row. Refine the winning 12-bit bin by 10 + 10 bits.
// Contiguous descending bin groups let the scan locate the unique pivot owner.
STRIX_DSA_HD inline void select(const float *scores, unsigned n, unsigned *ids, Workspace &s) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr unsigned workers = 256;
    const unsigned tid = threadIdx.x;
#else
    constexpr unsigned workers = 1, tid = 0;
#endif
    if (!tid) {
        s.prefix = 0;
        s.need = top;
    }
    unsigned mask = 0;
    for (unsigned pass = 0; pass < 3; ++pass) {
        const unsigned shift = 20 - 10 * pass, bins = pass ? 1024 : 4096;
        for (unsigned j = tid; j < bins; j += workers) s.hist[j] = 0;
        barrier();
        const unsigned prefix = s.prefix, need = s.need;
        for (unsigned i = tid; i < n; i += workers) {
            const unsigned v = ordered(scores[i]);
            if ((v & mask) != prefix) continue;
            const unsigned bin = (~v >> shift) & (bins - 1);
#if defined(__HIP_DEVICE_COMPILE__)
            atomicAdd(&s.hist[bin], 1U);
#else
            ++s.hist[bin];
#endif
        }
        barrier();
        const unsigned begin = tid * (bins / workers), end = begin + bins / workers;
        unsigned sum = 0, total = 0;
        for (unsigned j = begin; j < end; ++j) sum += s.hist[j];
        const unsigned through = scan(sum, s, total);
        if (through >= need && through - sum < need) {
            unsigned rank = need - (through - sum), j = begin;
            while (rank > s.hist[j]) rank -= s.hist[j++];
            s.prefix = prefix | ((bins - 1 - j) << shift);
            s.need = rank;
        }
        mask |= (bins - 1) << shift;
        barrier();
    }
    // Scan strict winners and ties together, retaining key order across tiles.
    unsigned written = 0, remaining = s.need;
    for (unsigned start = 0; start < n && written < top; start += workers) {
        const unsigned i = start + tid;
        const unsigned v = i < n ? ordered(scores[i]) : 0;
        const unsigned flag = v > s.prefix ? 65536U : unsigned(v == s.prefix && i < n);
        unsigned total = 0;
        const unsigned before = scan(flag, s, total) - flag;
        const unsigned ties = before & 65535U, batch = total & 65535U;
        if (flag == 65536U || (flag && ties < remaining))
            ids[written + (before >> 16) + (ties < remaining ? ties : remaining)] = i;
        const unsigned used = batch < remaining ? batch : remaining;
        remaining -= used;
        written += (total >> 16) + used;
    }
}
} // namespace detail

// Scores may have arbitrary padding and future keys beyond the causal prefix.
inline unsigned select_cpu(const float *scores, unsigned n, unsigned *ids) {
    if (n <= top) return 0; // dense route, no scratch or IDs required
    detail::Workspace s;
    detail::select(scores, n, ids, s);
    return top;
}

#if defined(__HIPCC__)
// Four waves partition 512 keys. Each wave scores both 16-row fragments
// against the same decoded key, preserving the original head and dot order.
// Tell the allocator the actual block size. Budgeting for a larger block
// can cause spills even though LDS already limits residency.
inline constexpr unsigned score_threads = 4 * 32;
template<unsigned H>
__global__ __attribute__((amdgpu_flat_work_group_size(score_threads, score_threads)))
void score_kernel(const float *q, const float *weights, const std::uint8_t *keys,
                  const float *scales, float *scores, unsigned base, unsigned rows, unsigned ld) {
#if STRIX_HAS_WMMA_F16_W32
    using Half16 = _Float16 __attribute__((ext_vector_type(16)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    using Bytes = std::uint8_t __attribute__((ext_vector_type(16)));
    static_assert(H == 4 || H == 8);
    constexpr unsigned steps = dim / 16;
    __shared__ Half16 staged[H][steps][32]; // 32 or 64 KiB, contiguous rows per step
    const unsigned first = blockIdx.y * 32, start = blockIdx.x * 512;
    const unsigned end = base + (first + 32 < rows ? first + 32 : rows);
    if (start >= end) return;

    for (unsigned i = threadIdx.x; i < 32 * H * steps; i += blockDim.x) {
        const unsigned row = i / (H * steps), h = (i / steps) % H, t = i % steps;
        Half16 a{};
        if (first + row < rows) {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                a[j] = (_Float16)q[size_t(first) * H * dim + i * 16 + j];
        }
        staged[h][t][row] = a;
    }
    __syncthreads();

    const unsigned lane = threadIdx.x % 16, parity = (threadIdx.x / 16) % 2;
    for (unsigned tile = start + (threadIdx.x / 32) * 16; tile < start + 512 && tile < end; tile += 64) {
        const unsigned k = tile + lane;
        Half16 b[steps]{};
        if (k < end) {
#pragma unroll
            for (unsigned t = 0; t < steps; ++t) {
                const Bytes bytes = *reinterpret_cast<const Bytes *>(keys + size_t(k) * dim + t * 16);
#pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                    b[t][j] = (_Float16)sf::e4m3(bytes[j]);
            }
        }
        Float8 sum[2]{};
#pragma unroll 1
        for (unsigned h = 0; h < H; ++h) {
            Float8 dot[2]{};
            strix::attn_core::idx::score_fragment(dot,
                [&](unsigned f, unsigned t) { return staged[h][t][16 * f + lane]; },
                [&](unsigned t) { return b[t]; },
                [](Half16 x, Half16 y, Float8 z) { return STRIX_HIP_WMMA_F16(x, y, z); });
#pragma unroll
            for (unsigned f = 0; f < 2; ++f) {
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned row = first + 16 * f + 2 * j + parity;
                    if (row < rows)
                        sum[f][j] = accumulate<H>(sum[f][j], dot[f][j], weights[size_t(row) * H + h]);
                }
            }
        }
#pragma unroll
        for (unsigned f = 0; f < 2; ++f) {
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned row = first + 16 * f + 2 * j + parity;
                if (row < rows && k <= base + row) scores[size_t(row) * ld + k] = sum[f][j] * scales[k];
            }
        }
    }
#else
    __builtin_trap();
#endif
}

static __global__ void select_kernel(const float *scores, unsigned ld, unsigned base,
                                     unsigned *ids, unsigned *counts) {
    __shared__ detail::Workspace s;
    const unsigned row = blockIdx.x;
    detail::select(scores + size_t(row) * ld, base + row + 1, ids + size_t(row) * top, s);
    if (!threadIdx.x) counts[row] = top;
}

// Pass the admitted image target and a bounded chunk. All buffers are row-major
// for the full chunk, including the dense prefix whose outputs remain untouched.
// q[rows,H,128], weights[rows,H], keys[ld,128] (16-byte aligned), scales[ld],
// scores[score_elements(rows, ld)] (reused on stream),
// ids[rows,2048], counts[rows]. Decode is rows=1. base is the first absolute position.
template<unsigned H>
inline hipError_t launch(arch::Target target, const float *q, const float *weights,
                         const std::uint8_t *keys, const float *scales, float *scores,
                         unsigned *ids, unsigned *counts, unsigned base, unsigned rows,
                         unsigned ld, hipStream_t stream) {
    const unsigned skip = dense_rows(base, rows);
    if (skip == rows) return hipSuccess;
    if (target != arch::Target::Gfx1151) return hipErrorNotSupported;
    if (!q || !weights || !keys || !scales || !scores || !ids || !counts ||
        (reinterpret_cast<std::uintptr_t>(keys) & 15U) || !score_rows(rows, ld) || base > ld || rows > ld - base || rows > 65535U * 16)
        return hipErrorInvalidValue;
    for (unsigned offset = skip; offset < rows;) {
        const unsigned batch = score_rows(rows - offset, ld);
        const dim3 grid((base + offset + batch + 511) / 512, (batch + 31) / 32);
        score_kernel<H><<<grid, score_threads, 0, stream>>>(q + size_t(offset) * H * dim, weights + size_t(offset) * H,
            keys, scales, scores, base + offset, batch, ld);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        const unsigned cached = cached_select_rows(base + offset, batch, ld);
        if (cached) {
            rows::select_kernel<<<cached, rows::threads, 0, stream>>>(scores, ld, base + offset,
                ids + size_t(offset) * top, counts + offset);
            if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        }
        if (cached < batch) {
            const unsigned first = offset + cached;
            select_kernel<<<batch - cached, 256, 0, stream>>>(scores + size_t(cached) * ld,
                ld, base + first, ids + size_t(first) * top, counts + first);
            if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        }
        offset += batch;
    }
    return hipSuccess;
}
#endif
} // namespace strix::hip::core::dsa
#undef STRIX_DSA_HD
