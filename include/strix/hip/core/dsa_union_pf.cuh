#pragma once

#include <cstddef>
#include "strix/attn_rowgroup_union.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_DSA_UNION_HD __host__ __device__ inline
#else
#define STRIX_DSA_UNION_HD inline
#endif

namespace strix::hip::core::dsa {

struct UnionWorkspace {
    static constexpr unsigned width = 2048, workers = 256;
    std::uint32_t lists[4 * width];
    std::uint16_t prefix[4 * (width + 1)];
    unsigned totals[workers], sort_needed;
};

enum class UnionStatus { ok, invalid, overflow };
struct UnionResult {
    UnionStatus status;
    unsigned count; // required capacity on overflow
};

STRIX_DSA_UNION_HD void union_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

// One sparse group, starting at row 4*g. Call collectively with a 1D block
// of 256 threads and shared workspace, or once on CPU. counts may be null
// for full rows. Each count must fit both stride and width. Supply disjoint
// output slices at offset g*capacity. Only [0,count) is live on success.
// D3 stages keys[u] once and admits query r iff masks[u] & (1u << r).
// Failure writes neither output. Retry overflow or use ungrouped attention.
STRIX_DSA_UNION_HD UnionResult union_group(
    const std::uint32_t* ids, const unsigned* counts, unsigned rows, unsigned stride,
    std::uint32_t* keys, std::uint8_t* masks, unsigned capacity, UnionWorkspace& s) {
    namespace rg = strix::attn::rowgroup;
    constexpr unsigned k = UnionWorkspace::width;
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr unsigned workers = UnionWorkspace::workers;
    const unsigned tid = threadIdx.x;
    if (blockDim.x != workers || blockDim.y != 1 || blockDim.z != 1)
        return {UnionStatus::invalid, 0};
#else
    constexpr unsigned workers = 1, tid = 0;
#endif
    if (!ids || !rows || rows > 4 || (capacity && (!keys || !masks)))
        return {UnionStatus::invalid, 0};
    unsigned n[4]{};
    for (unsigned r = 0; r < rows; ++r) {
        n[r] = counts ? counts[r] : stride;
        if (n[r] > stride || n[r] > k) return {UnionStatus::invalid, 0};
    }

    bool inversion = false;
    for (unsigned i = tid; i < rows * k; i += workers) {
        const unsigned r = i / k, j = i % k;
        const auto* row = ids + std::size_t(r) * stride;
        s.lists[i] = j < n[r] ? row[j] : UINT32_MAX;
        if (j && j < n[r] && row[j] < row[j - 1]) inversion = true;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    if (!tid) s.sort_needed = 0;
    union_barrier();
    if (inversion) atomicOr(&s.sort_needed, 1U);
    union_barrier();
    inversion = s.sort_needed != 0;
#endif
    // Independent bitonic networks for unordered lists. Padding sorts last,
    // even when a real key is UINT32_MAX (lengths determine validity).
    if (inversion) {
        for (unsigned span = 2; span <= k; span *= 2) {
            for (unsigned d = span / 2; d; d /= 2) {
                for (unsigned p = tid; p < rows * k / 2; p += workers) {
                    const unsigned i = 2 * p - (p % d);
                    auto& a = s.lists[i];
                    auto& b = s.lists[i + d];
                    if ((i % k & span) ? a < b : a > b) {
                        const auto tmp = a;
                        a = b;
                        b = tmp;
                    }
                }
                union_barrier();
            }
        }
    }

    // Only the first copy in the earliest selecting row owns a key.
    // Thus lower_bound still points at the correct exclusive prefix
    // when an input row has repeated keys.
    for (unsigned i = tid; i < rows * k; i += workers) {
        const unsigned r = i / k, j = i % k;
        if (j < n[r])
            s.prefix[i + r] = (!j || s.lists[i] != s.lists[i - 1]) &&
                              rg::owned(s.lists, k, n, r, s.lists[i]);
    }
    union_barrier();
    // Scan contiguous segments per row, then add preceding segment totals.
    constexpr unsigned segments = workers == 1 ? 1 : workers / 4;
    constexpr unsigned length = k / segments;
    const unsigned segment = tid % segments;
    const unsigned start = segment * length;
    for (unsigned r = tid / segments; r < 4; r += workers / segments) {
        auto* pre = s.prefix + r * (k + 1);
        unsigned sum = 0;
        for (unsigned j = start; j < start + length && j < n[r]; ++j) {
            const unsigned flag = pre[j];
            pre[j] = static_cast<std::uint16_t>(sum);
            sum += flag;
        }
        s.totals[tid] = sum;
        union_barrier();
        unsigned offset = 0;
        for (unsigned q = 0; q < segment; ++q) offset += s.totals[tid - segment + q];
        for (unsigned j = start; j < start + length && j < n[r]; ++j)
            pre[j] = static_cast<std::uint16_t>(pre[j] + offset);
#if defined(__HIP_DEVICE_COMPILE__)
        if (segment + 1 != segments) continue;
#endif
        pre[n[r]] = static_cast<std::uint16_t>(offset + sum);
    }
    union_barrier();
    unsigned count = 0;
    for (unsigned r = 0; r < rows; ++r) count += s.prefix[r * (k + 1) + n[r]];
    union_barrier();
    if (count > capacity) return {UnionStatus::overflow, count};
    for (unsigned i = tid; i < rows * k; i += workers) {
        const unsigned r = i / k, j = i % k;
        if (j >= n[r] || s.prefix[i + r] == s.prefix[i + r + 1]) continue;
        unsigned mask;
        const unsigned u = rg::rank_and_mask<4>(s.lists, k, n, s.prefix, k + 1, r, j, mask);
        keys[u] = s.lists[i];
        masks[u] = static_cast<std::uint8_t>(mask);
    }
    union_barrier();
    return {UnionStatus::ok, count};
}

STRIX_DSA_UNION_HD UnionResult union_prefill_group(
    unsigned group, const std::uint32_t* ids, const unsigned* counts, unsigned rows,
    unsigned stride, std::uint32_t* keys, std::uint8_t* masks, unsigned capacity,
    UnionWorkspace& workspace) {
    if (!rows || group > (rows - 1) / 4 || !ids || (capacity && (!keys || !masks)))
        return {UnionStatus::invalid, 0};
    const unsigned first = group * 4;
    const auto offset = std::size_t(group) * capacity;
    return union_group(ids + std::size_t(first) * stride, counts ? counts + first : nullptr,
                       rows - first < 4 ? rows - first : 4, stride,
                       keys ? keys + offset : nullptr, masks ? masks + offset : nullptr,
                       capacity, workspace);
}

} // namespace strix::hip::core::dsa
#undef STRIX_DSA_UNION_HD
