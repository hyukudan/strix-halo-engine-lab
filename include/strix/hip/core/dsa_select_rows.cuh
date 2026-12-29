#pragma once

#include <cstddef>
#include <cstdint>
#include "strix/weight/formats/scalar_float.hpp"
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#define STRIX_ROWS_HD __host__ __device__ __forceinline__
#else
#define STRIX_ROWS_HD inline
#endif

namespace strix::hip::core::dsa::rows {
inline constexpr unsigned k = 2048, threads = 1024, tile = threads * 4, limit = tile * 4;

namespace impl {
struct Entry { unsigned value, id; };
struct Scratch {
    Entry list[k + tile];
    unsigned hist[2048], waves[32], prefix, need;
};
static_assert(sizeof(Scratch) <= 65536);

#if defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned workers = threads;
#define STRIX_ROWS_UNROLL _Pragma("unroll")
#else
constexpr unsigned workers = 1;
#define STRIX_ROWS_UNROLL
#endif

STRIX_ROWS_HD void sync() {
#if defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

// Exclusive offset and block total. The first wave scans all 32 wave totals.
STRIX_ROWS_HD unsigned offset(unsigned x, Scratch &s, unsigned &total) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    unsigned sum = x;
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned prev = __shfl_up(sum, d, 32);
        if (lane >= d) sum += prev;
    }
    if (lane == 31) s.waves[wave] = sum;
    sync();
    if (!wave) {
        unsigned v = s.waves[lane];
        for (unsigned d = 1; d < 32; d *= 2) {
            const unsigned prev = __shfl_up(v, d, 32);
            if (lane >= d) v += prev;
        }
        s.waves[lane] = v;
    }
    sync();
    total = s.waves[31];
    sum += wave ? s.waves[wave - 1] : 0;
    sync();
    return sum - x;
#else
    (void)s;
    total = x;
    return 0;
#endif
}

STRIX_ROWS_HD unsigned key(float x) {
    const unsigned u = x == 0.f ? 0U : weight::scalar_float::f2u(x);
    return u ^ ((u >> 31) ? ~0U : 0x80000000U);
}

STRIX_ROWS_HD void load(const float *p, unsigned i, unsigned n, unsigned *out) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (i + 4 <= n && !(reinterpret_cast<std::uintptr_t>(p + i) & 15U)) {
        const float4 v = *reinterpret_cast<const float4 *>(p + i);
        out[0] = key(v.x);
        out[1] = key(v.y);
        out[2] = key(v.z);
        out[3] = key(v.w);
        return;
    }
#endif
    for (unsigned j = 0; j < 4; ++j)
        out[j] = i + j < n ? key(p[i + j]) : 0;
}

STRIX_ROWS_HD void add(unsigned &bin) {
#if defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(&bin, 1U);
#else
    ++bin;
#endif
}

template<unsigned Bins>
STRIX_ROWS_HD void clear(Scratch &s, unsigned tid) {
    for (unsigned i = tid; i < Bins; i += workers) s.hist[i] = 0;
    sync();
}

template<unsigned Bins, unsigned Shift>
STRIX_ROWS_HD void pivot(Scratch &s, unsigned tid, unsigned prefix, unsigned need) {
    sync();
    constexpr unsigned width = Bins / workers;
    unsigned j = tid * width, sum = 0, total;
    for (unsigned i = 0; i < width; ++i) sum += s.hist[j + i];
    const unsigned before = offset(sum, s, total);
    if (before < need && before + sum >= need) {
        unsigned rank = need - before;
        while (rank > s.hist[j]) rank -= s.hist[j++];
        s.prefix = prefix | ((Bins - 1 - j) << Shift);
        s.need = rank;
    }
    sync();
}

constexpr unsigned per = (k + tile) / workers;
template<unsigned Bits, unsigned Shift>
STRIX_ROWS_HD void refine(Scratch &s, unsigned tid, const Entry *local) {
    constexpr unsigned bins = 1U << Bits;
    const unsigned prefix = s.prefix, need = s.need;
    clear<bins>(s, tid);
    STRIX_ROWS_UNROLL
    for (unsigned j = 0; j < per; ++j) {
        const unsigned v = local[j].value;
        if ((v >> (Bits + Shift)) == (prefix >> (Bits + Shift)))
            add(s.hist[(~v >> Shift) & (bins - 1)]);
    }
    pivot<bins, Shift>(s, tid, prefix, need);
}

// List order is key order. Snapshot before compacting in place. Each lane
// emits its six slots from a bitmap, spending the tie quota in ID order.
STRIX_ROWS_HD void trim(Scratch &s, unsigned tid, unsigned count, unsigned *output) {
    Entry local[per];
    STRIX_ROWS_UNROLL
    for (unsigned j = 0; j < per; ++j) {
        const unsigned i = tid * per + j;
        local[j] = i < count ? s.list[i] : Entry{};
    }
    refine<11, 10>(s, tid, local);
    refine<10, 0>(s, tid, local);
    unsigned flags = 0, total;
    STRIX_ROWS_UNROLL
    for (unsigned j = 0; j < per; ++j)
        flags += local[j].value > s.prefix ? 65536U : unsigned(local[j].value == s.prefix);
    const unsigned before = offset(flags, s, total);
    unsigned ties = before & 65535U;
    unsigned pos = (before >> 16) + (ties < s.need ? ties : s.need);
    for (unsigned b = 0; b < per; b += 32) {
        unsigned mask = 0;
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < (per < 32 ? per : 32); ++j) {
            const unsigned v = local[b + j].value;
            if (v > s.prefix || (v == s.prefix && ties++ < s.need)) mask |= 1U << j;
        }
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < (per < 32 ? per : 32); ++j) {
            if (!(mask & (1U << j))) continue;
            if (output) output[pos++] = local[b + j].id;
            else s.list[pos++] = local[b + j];
        }
    }
    sync();
}

template<bool Cached>
STRIX_ROWS_HD void select(const float *p, unsigned n, unsigned *ids, Scratch &s, unsigned tid) {
    constexpr unsigned width = tile / workers;
    // Four unrolled float4 groups per lane on short rows. Longer rows
    // reuse one group and stream the scores again after the first pivot.
    unsigned cache[Cached ? 4 * width : width];
    clear<2048>(s, tid);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll (Cached ? 4 : 1)
#endif
    for (unsigned t = 0; t < (Cached ? 4U : (n + tile - 1) / tile); ++t) {
        const unsigned start = t * tile + tid * width;
        unsigned *v = cache + (Cached ? t * width : 0);
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < width; j += 4) load(p, start + j, n, v + j);
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < width; ++j)
            if (v[j]) add(s.hist[~v[j] >> 21]);
    }
    pivot<2048, 21>(s, tid, 0, k);
    const unsigned cutoff = s.prefix, rank = s.need;
    unsigned count = 0, strict = 0;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll (Cached ? 4 : 1)
#endif
    for (unsigned t = 0; t < (Cached ? 4U : (n + tile - 1) / tile); ++t) {
        const unsigned start = t * tile + tid * width;
        if (t * tile >= n) continue;
        unsigned *v = cache + (Cached ? t * width : 0);
        if (!Cached) {
            STRIX_ROWS_UNROLL
            for (unsigned j = 0; j < width; j += 4) load(p, start + j, n, v + j);
        }
        unsigned hits = 0, total;
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < width; ++j)
            hits += unsigned(v[j] >= cutoff) + (unsigned((v[j] >> 21) > (cutoff >> 21)) << 16);
        unsigned pos = count + (offset(hits, s, total) & 65535U);
        STRIX_ROWS_UNROLL
        for (unsigned j = 0; j < width; ++j)
            if (v[j] >= cutoff) s.list[pos++] = {v[j], start + j};
        count += total & 65535U;
        strict += total >> 16;
        sync();
        // Only the winning bin can overflow. All strictly higher bins
        // survive each trim, so the original within-bin rank stays valid.
        const bool last = (t + 1) * tile >= n;
        if (last || count > k) {
            if (!tid) {
                s.prefix = cutoff;
                // Earlier tiles may not yet contain all strict winners.
                s.need = rank;
            }
            sync();
            trim(s, tid, count, last ? ids : nullptr);
            count = strict + rank;
        }
    }
}
} // namespace impl

inline unsigned select_cpu(const float *scores, unsigned n, unsigned *ids) {
    if (n <= k) return 0;
    impl::Scratch s;
    s.prefix = 0;
    s.need = 0;
    if (n <= limit) impl::select<true>(scores, n, ids, s, 0);
    else impl::select<false>(scores, n, ids, s, 0);
    return k;
}

#if defined(__HIPCC__)
// Same sparse suffix and gfx1151 admission as dsa::launch. One block per row.
static __global__ __launch_bounds__(1024) void select_kernel(
    const float *scores, unsigned ld, unsigned base, unsigned *ids, unsigned *counts) {
    __shared__ impl::Scratch s;
    const unsigned row = blockIdx.x, n = base + row + 1;
    const float *p = scores + std::size_t(row) * ld;
    unsigned *out = ids + std::size_t(row) * k;
    if (n <= limit) impl::select<true>(p, n, out, s, threadIdx.x);
    else impl::select<false>(p, n, out, s, threadIdx.x);
    if (!threadIdx.x) counts[row] = k;
}
#endif
} // namespace strix::hip::core::dsa::rows
#undef STRIX_ROWS_HD
#undef STRIX_ROWS_UNROLL
