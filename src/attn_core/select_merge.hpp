#pragma once
// Windowed top-k merge of a pooled indexer (shared; HIP). One block per query row keeps the top-k pool keys of the
// composite view retained[0, old) then window[0, added): ties broken by view order, survivors written in view order with
// their pool IDs, and on the last window the pool list expanded to token positions plus the open tail. The list is an
// integer set / order property, so any schedule that keeps it is bitwise the same output.
//
// Schedule (select v2): 256 threads, the radix digit search as one wave scan of the 256 counts, compaction of
// 4 * threads view entries per round as 4 consecutive entries per thread with exclusive counts from a wave scan plus the
// per-wave totals (4 barriers per round instead of the 40 of a Hillis-Steele scan of 1024).
//
// S supplies the shape: kPool (rows per pool), kRetained (top-k pools kept), kWindow (pools added per window),
// kTokenStride (token list stride per row), kThreads (256) and kWaves (kThreads / wave width).
// keys_all[row * cap]: [0, kRetained) the retained keys, [kRetained, kRetained + kWindow) the window's keys.
#include "attn_core/select.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace strix::attn_core::select {

template <class S>
__global__ __launch_bounds__(S::kThreads) void merge_window_kernel(std::uint32_t* keys_all, unsigned cap, unsigned t0,
                                                          unsigned pool_begin, bool last,
                                                          std::uint32_t* tokens_all, std::uint32_t* n_all) {
    static_assert(S::kRetained % S::kThreads == 0, "the expansion takes kRetained / kThreads retained pools per thread");
    static_assert(S::kThreads == 256, "the digit search holds one of the 256 radix counts per thread");
    using Policy = QuadPolicy<S::kPool, S::kThreads, S::kWaves>;
    constexpr unsigned kRetained = S::kRetained, kPool = S::kPool, kThreads = S::kThreads;
    __shared__ unsigned hist[256];
    __shared__ unsigned ws[S::kWaves];
    __shared__ unsigned sh_digit, sh_rem;
    __shared__ unsigned retained_keys[kRetained], retained_ids[kRetained];
    const unsigned l = threadIdx.x, row = blockIdx.x, t = t0 + row;
    const unsigned P = (t + 1) / kPool;
    std::uint32_t* tokens = tokens_all + static_cast<std::size_t>(row) * S::kTokenStride;
    if (P <= kRetained) {
        all_tokens<kThreads>(l, t, tokens, n_all + row);
        return;
    }
    std::uint32_t* keys = keys_all + static_cast<std::size_t>(row) * cap;
    const unsigned old = pool_begin < kRetained ? pool_begin : kRetained;
    const unsigned remaining = P > pool_begin ? P - pool_begin : 0U;
    const unsigned added = remaining < S::kWindow ? remaining : S::kWindow;
    const unsigned count = old + added, k = count < kRetained ? count : kRetained;
    for (unsigned p = l; p < old; p += kThreads) {
        retained_keys[p] = keys[p];
        retained_ids[p] = tokens[p];
    }
    __syncthreads();
    const bool all = count <= kRetained;  // every view entry survives (the reference merge: K* = 0 and the count test)
    unsigned prefix = 0, mask = 0, rem = k;
    for (int shift = 24; !all && shift >= 0; shift -= 8) {
        hist[l] = 0;
        __syncthreads();
        for (unsigned p = l; p < count; p += kThreads) {
            const unsigned key = p < old ? retained_keys[p] : keys[kRetained + p - old];
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255U], 1U);
        }
        __syncthreads();
        // thread l holds digit 255 - l; the chosen digit is where the descending count first reaches rem (the reference's serial walk)
        const unsigned h = hist[255 - l];
        unsigned tot;
        const unsigned above = sel2_excl_scan<Policy>(h, ws, tot);
        if (above < rem && above + h >= rem) {
            sh_digit = 255 - l;
            sh_rem = rem - above;
        }
        __syncthreads();
        prefix |= sh_digit << shift;
        mask |= 255U << shift;
        rem = sh_rem;
        __syncthreads();  // sh_* and hist are rewritten by the next pass
    }
    const unsigned kstar = prefix, take_eq = rem;
    unsigned carry_eq = 0, carry_out = 0;
    // Outputs land at [0, k) with k <= kRetained: never a window key still to be read at kRetained + p - old.
    for (unsigned base = 0; base < count; base += 4 * kThreads) {
        unsigned key[4], eq_n = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned p = base + 4 * l + i;
            key[i] = p < count ? (p < old ? retained_keys[p] : keys[kRetained + p - old]) : 0U;
            eq_n += (p < count && key[i] == kstar) ? 1U : 0U;
        }
        unsigned eq_tot;
        unsigned eq_rank = carry_eq + sel2_excl_scan<Policy>(eq_n, ws, eq_tot);
        bool sel[4];
        unsigned sel_n = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned p = base + 4 * l + i;
            const bool eq = p < count && key[i] == kstar;
            sel[i] = p < count && (all || key[i] > kstar || (eq && eq_rank < take_eq));
            eq_rank += eq ? 1U : 0U;
            sel_n += sel[i] ? 1U : 0U;
        }
        unsigned sel_tot;
        unsigned at = carry_out + sel2_excl_scan<Policy>(sel_n, ws, sel_tot);
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            if (sel[i]) {
                const unsigned p = base + 4 * l + i;
                keys[at] = key[i];
                tokens[at] = p < old ? retained_ids[p] : pool_begin + p - old;
                ++at;
            }
        carry_eq += eq_tot;
        carry_out += sel_tot;
    }
    if (!last) return;
    __syncthreads();  // the compact list is complete
    // Read every retained ID before expansion overwrites the compact list.
    unsigned pool[kRetained / kThreads];
#pragma unroll
    for (unsigned j = 0; j < kRetained / kThreads; ++j) {
        const unsigned at = l + j * kThreads;
        pool[j] = at < carry_out ? tokens[at] : 0U;
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < kRetained / kThreads; ++j) {
        const unsigned at = l + j * kThreads;
        if (at < carry_out)
            for (unsigned jj = 0; jj < kPool; ++jj) tokens[at * kPool + jj] = pool[j] * kPool + jj;
    }
    if (l == 0) {
        unsigned n = carry_out * kPool;
        for (unsigned pos = P * kPool; pos <= t; ++pos) tokens[n++] = pos;
        n_all[row] = n;
    }
}

}  // namespace strix::attn_core::select
