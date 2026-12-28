#pragma once

#include "strix/serve/pair_sampling.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::core {

struct PairTopkDeviceHeader {
    std::uint32_t count = 0;
    std::uint32_t nonfinite = 0;
};
static_assert(sizeof(PairTopkDeviceHeader) == 8U);

namespace pair_topk_detail {

constexpr unsigned kThreads = 256U;

__device__ __forceinline__ std::uint32_t float_to_order_key(float v) {
    if (v == 0.0F) v = 0.0F;  // normalize -0.0F and +0.0F to identical key
    const std::uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

// One workgroup (256 threads) per active row: extracts the exact local top-K
// (logit desc, global token id asc) plus a non-finite flag over [0, valid_count).
// Exact 4-pass 8-bit MSB radix select in LDS (~2.1 KiB LDS, 0 scratch spills).
static __global__ void pair_topk_radix_kernel(const float* __restrict__ logits, std::size_t stride,
                                       std::uint32_t base, std::uint32_t valid_count,
                                       const std::uint32_t* __restrict__ row_indices,
                                       const std::uint32_t* __restrict__ row_ks,
                                       std::uint32_t max_k,
                                       PairTopkDeviceHeader* __restrict__ headers,
                                       serve::PairTopkEntry* __restrict__ entries) {
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t eq_counts[kThreads];
    __shared__ std::uint32_t s_nonfinite;
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_remaining;
    __shared__ std::uint32_t s_gt_count;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row_idx = row_indices[slot];
    const std::uint32_t k = row_ks[slot];
    const float* __restrict__ row = logits + static_cast<std::size_t>(row_idx) * stride;
    serve::PairTopkEntry* __restrict__ out = entries + static_cast<std::size_t>(slot) * max_k;

    if (tid == 0U) {
        s_nonfinite = 0U;
        s_prefix = 0U;
        s_remaining = k;
        s_gt_count = 0U;
    }
    __syncthreads();

    if (valid_count == 0U || k == 0U) {
        if (tid == 0U) headers[slot] = {0U, 0U};
        return;
    }

    // Fast path: whole local slice fits in K entries.
    if (valid_count <= k) {
        bool bad = false;
        for (std::uint32_t i = tid; i < valid_count; i += kThreads) {
            const float v = row[i];
            if (!isfinite(v)) bad = true;
            else out[i] = {v, base + i};
        }
        if (bad) atomicOr(&s_nonfinite, 1U);
        __syncthreads();
        if (tid == 0U) headers[slot] = {s_nonfinite ? 0U : valid_count, s_nonfinite};
        return;
    }

    // Contiguous per-thread slice [begin, end) preserves ascending token-id order for tie-breaking.
    const std::uint32_t per = (valid_count + kThreads - 1U) / kThreads;
    const std::uint32_t begin = tid * per;
    const std::uint32_t end = begin < valid_count ? (begin + per < valid_count ? begin + per : valid_count) : valid_count;

    // 4 passes of 8-bit MSB radix selection: finds exact K-th largest key + tie count.
    std::uint32_t mask = 0U;
    for (unsigned pass = 0U; pass < 4U; ++pass) {
        const unsigned shift = 24U - pass * 8U;
        hist[tid] = 0U;
        __syncthreads();

        const std::uint32_t prefix = s_prefix;
        bool bad = false;
        for (std::uint32_t i = begin; i < end; ++i) {
            const float v = row[i];
            if (pass == 0U && !isfinite(v)) {
                bad = true;
                continue;
            }
            const std::uint32_t key = float_to_order_key(v);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFU], 1U);
        }
        if (pass == 0U && bad) atomicOr(&s_nonfinite, 1U);
        __syncthreads();

        if (s_nonfinite != 0U) {
            if (tid == 0U) headers[slot] = {0U, 1U};
            return;
        }

        if (tid == 0U) {
            std::uint32_t rem = s_remaining;
            std::uint32_t chosen = 0U;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t c = hist[b];
                if (c < rem) {
                    rem -= c;
                } else {
                    chosen = static_cast<std::uint32_t>(b);
                    break;
                }
            }
            s_prefix = prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
        mask |= (0xFFU << shift);
    }

    const std::uint32_t thresh = s_prefix;
    const std::uint32_t eq_needed = s_remaining;

    // Pass 4a: emit strictly greater entries and count ties per contiguous thread slice.
    std::uint32_t my_eq = 0U;
    for (std::uint32_t i = begin; i < end; ++i) {
        const float v = row[i];
        const std::uint32_t key = float_to_order_key(v);
        if (key > thresh) {
            const std::uint32_t pos = atomicAdd(&s_gt_count, 1U);
            if (pos < k) out[pos] = {v, base + i};
        } else if (key == thresh) {
            ++my_eq;
        }
    }
    eq_counts[tid] = my_eq;
    __syncthreads();

    // Exclusive prefix sum over the 256 thread tie counts (ascending token-id order).
    for (std::uint32_t step = 1U; step < kThreads; step <<= 1U) {
        const std::uint32_t val = tid >= step ? eq_counts[tid - step] : 0U;
        __syncthreads();
        eq_counts[tid] += val;
        __syncthreads();
    }
    const std::uint32_t eq_base = eq_counts[tid] - my_eq;
    const std::uint32_t gt_count = s_gt_count;

    // Pass 4b: emit only the lowest `eq_needed` tied token IDs.
    if (my_eq != 0U && eq_base < eq_needed) {
        std::uint32_t written = 0U;
        const std::uint32_t take = eq_needed - eq_base;
        for (std::uint32_t i = begin; i < end && written < take; ++i) {
            const float v = row[i];
            if (float_to_order_key(v) == thresh) {
                out[gt_count + eq_base + written] = {v, base + i};
                ++written;
            }
        }
    }

    if (tid == 0U) headers[slot] = {k, 0U};
}

inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string("hip_pair_topk: ") + what + ": " + hipGetErrorString(err));
}

}  // namespace pair_topk_detail

class HipPairTopkScratch {
public:
    HipPairTopkScratch() = default;
    HipPairTopkScratch(const HipPairTopkScratch&) = delete;
    HipPairTopkScratch& operator=(const HipPairTopkScratch&) = delete;
    ~HipPairTopkScratch() { release(); }

    void release() noexcept {
        if (d_rows_) (void)hipFree(d_rows_);
        if (d_ks_) (void)hipFree(d_ks_);
        if (d_headers_) (void)hipFree(d_headers_);
        if (d_entries_) (void)hipFree(d_entries_);
        d_rows_ = nullptr;
        d_ks_ = nullptr;
        d_headers_ = nullptr;
        d_entries_ = nullptr;
        cap_rows_ = 0U;
        cap_entries_ = 0U;
    }

    std::vector<serve::PairTopkRow> extract(const float* d_logits, std::size_t stride,
                                            std::uint32_t base, std::uint32_t valid_count,
                                            std::span<const std::size_t> rows,
                                            std::span<const std::uint32_t> ks,
                                            hipStream_t stream = nullptr) {
        if (rows.size() != ks.size())
            throw std::invalid_argument("hip_pair_topk: rows and ks size mismatch");
        if (rows.empty()) return {};
        const std::uint32_t n = static_cast<std::uint32_t>(rows.size());
        std::uint32_t max_k = 0U;
        h_rows_.resize(n);
        for (std::uint32_t i = 0U; i < n; ++i) {
            h_rows_[i] = static_cast<std::uint32_t>(rows[i]);
            max_k = std::max(max_k, ks[i]);
        }
        if (max_k == 0U || max_k > serve::kPairTopkMax)
            throw std::invalid_argument("hip_pair_topk: top_k out of range");

        const std::size_t need_entries = static_cast<std::size_t>(n) * max_k;
        if (n > cap_rows_) {
            if (d_rows_) (void)hipFree(d_rows_);
            if (d_ks_) (void)hipFree(d_ks_);
            if (d_headers_) (void)hipFree(d_headers_);
            d_rows_ = nullptr;
            d_ks_ = nullptr;
            d_headers_ = nullptr;
            pair_topk_detail::check_hip(hipMalloc(&d_rows_, n * sizeof(std::uint32_t)), "alloc rows");
            pair_topk_detail::check_hip(hipMalloc(&d_ks_, n * sizeof(std::uint32_t)), "alloc ks");
            pair_topk_detail::check_hip(hipMalloc(&d_headers_, n * sizeof(PairTopkDeviceHeader)), "alloc headers");
            cap_rows_ = n;
        }
        if (need_entries > cap_entries_) {
            if (d_entries_) (void)hipFree(d_entries_);
            d_entries_ = nullptr;
            pair_topk_detail::check_hip(hipMalloc(&d_entries_, need_entries * sizeof(serve::PairTopkEntry)), "alloc entries");
            cap_entries_ = need_entries;
        }

        pair_topk_detail::check_hip(hipMemcpyAsync(d_rows_, h_rows_.data(), n * sizeof(std::uint32_t),
                                                   hipMemcpyHostToDevice, stream), "copy rows");
        pair_topk_detail::check_hip(hipMemcpyAsync(d_ks_, ks.data(), n * sizeof(std::uint32_t),
                                                   hipMemcpyHostToDevice, stream), "copy ks");
        hipLaunchKernelGGL(pair_topk_detail::pair_topk_radix_kernel,
                           dim3(n), dim3(pair_topk_detail::kThreads), 0, stream,
                           d_logits, stride, base, valid_count, d_rows_, d_ks_, max_k, d_headers_, d_entries_);
        pair_topk_detail::check_hip(hipGetLastError(), "launch pair_topk_radix_kernel");

        h_headers_.resize(n);
        h_entries_.resize(need_entries);
        pair_topk_detail::check_hip(hipMemcpyAsync(h_headers_.data(), d_headers_, n * sizeof(PairTopkDeviceHeader),
                                                   hipMemcpyDeviceToHost, stream), "copy headers");
        pair_topk_detail::check_hip(hipMemcpyAsync(h_entries_.data(), d_entries_, need_entries * sizeof(serve::PairTopkEntry),
                                                   hipMemcpyDeviceToHost, stream), "copy entries");
        pair_topk_detail::check_hip(hipStreamSynchronize(stream), "sync pair_topk");

        std::vector<serve::PairTopkRow> out(n);
        for (std::uint32_t i = 0U; i < n; ++i) {
            out[i].count = h_headers_[i].count;
            out[i].nonfinite = h_headers_[i].nonfinite;
            const auto first = h_entries_.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * max_k);
            out[i].entries.assign(first, first + static_cast<std::ptrdiff_t>(out[i].count));
        }
        return out;
    }

private:
    std::uint32_t* d_rows_ = nullptr;
    std::uint32_t* d_ks_ = nullptr;
    PairTopkDeviceHeader* d_headers_ = nullptr;
    serve::PairTopkEntry* d_entries_ = nullptr;
    std::uint32_t cap_rows_ = 0U;
    std::size_t cap_entries_ = 0U;
    std::vector<std::uint32_t> h_rows_;
    std::vector<PairTopkDeviceHeader> h_headers_;
    std::vector<serve::PairTopkEntry> h_entries_;
};

}  // namespace strix::core
