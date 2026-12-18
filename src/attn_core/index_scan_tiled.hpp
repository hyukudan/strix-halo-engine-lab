#pragma once
// Shared tiled scalar index-score scan (EXACT schedule; tile from strix/attn/index_scan_plan.hpp).
//
// A block scores a group of Rows query rows against Keys x kScanThreads key positions; key k of a thread sits at block
// offset k x kScanThreads + threadIdx.x, so every pass stays coalesced. Each thread decodes its keys once and scores
// them against every row of the group; the scores are staged in LDS (each thread owns its column, no barrier) and
// stored after the row loop, the incumbent scalar kernels' organisation. The score of (row, key) is the adapter's
// expression on that pair's operands only, so every tile writes the same bits to the same positions as the adapter's
// incumbent one-key, base-row kernel; positions no row stores stay unwritten.
//
// Scan bound (batch-local): a block whose first key is at or past the largest causal count of its row group returns,
// a row whose count does not reach the block is skipped, and a key is decoded only if some row of the group stores it.
//
// An engine adapter is a policy type P with
//   using View;                                        kernel argument (trivially copyable)
//   struct Key;                                        one key's decoded operands (registers)
//   struct Scope;                                      RAII per block (timing builds), may be empty
//   std::uint64_t max_keys(const View&)                the call's key bound (score row stride input)
//   unsigned rows(const View&)
//   std::uint64_t count(const View&, unsigned row)     the row's causal key count
//   bool filtered(const View&)                         a candidate filter is set (wanted() reads it)
//   bool wanted(const View&, unsigned row, std::uint64_t key)   the row stores this key's score
//   void load(const View&, std::uint64_t key, bool live, Key&)   zero operands when !live (no read)
//   template <unsigned K> void scores(const View&, unsigned row, const Key (&)[K], float (&)[K])
//                                                      the incumbent score expression of each key for the row
//   void store(const View&, unsigned row, std::uint64_t key, float score)
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_launch.hpp"
#include "strix/attn/index_scan_plan.hpp"

#include <cstdint>
#include <stdexcept>

namespace strix::attn_core::idx_scan {

inline constexpr unsigned kScanThreads = 256U;

template <class P, unsigned Rows, unsigned Keys>
__device__ __forceinline__ void tiled_body(const typename P::View& v) {
    static_assert(Rows * Keys <= ::strix::attn::index_scan::kMaxScoreWords, "score staging bound");
    namespace scan = ::strix::attn::index_scan;
    [[maybe_unused]] const typename P::Scope scope{};
    __shared__ float out_s[Rows][Keys * kScanThreads];
    const unsigned tid = threadIdx.x;
    const unsigned total = P::rows(v), r0 = blockIdx.y * Rows;
    const unsigned nr = total - r0 < Rows ? total - r0 : Rows;
    const std::uint64_t first = static_cast<std::uint64_t>(blockIdx.x) * (Keys * kScanThreads);
    std::uint64_t end = 0;
    for (unsigned r = r0; r < r0 + nr; ++r) {
        const std::uint64_t c = P::count(v, r);
        end = c > end ? c : end;
    }
    end = end < P::max_keys(v) ? end : P::max_keys(v);  // scan::batch_scan_end over the adapter's counts
    if (first >= end) return;
    const bool filtered = P::filtered(v);
    std::uint64_t t[Keys];
    bool live[Keys];
    typename P::Key key[Keys];
    bool any_live = false;
#pragma unroll
    for (unsigned k = 0; k < Keys; ++k) {
        t[k] = first + k * kScanThreads + tid;
        live[k] = t[k] < end;
        if (live[k] && filtered) {
            bool any = false;
            for (unsigned r = r0; r < r0 + nr && !any; ++r) any = P::wanted(v, r, t[k]);
            live[k] = any;
        }
        P::load(v, t[k], live[k], key[k]);
        any_live = any_live || live[k];
    }
    if (!any_live) return;  // per thread: no barrier below
#pragma unroll 1
    for (unsigned rr = 0; rr < nr; ++rr) {
        const unsigned r = r0 + rr;
        if (!scan::row_reaches(P::count(v, r), first)) continue;  // block-uniform
        float score[Keys];
        P::template scores<Keys>(v, r, key, score);
#pragma unroll
        for (unsigned k = 0; k < Keys; ++k) out_s[rr][k * kScanThreads + tid] = score[k];
    }
    for (unsigned rr = 0; rr < nr; ++rr) {
        const unsigned r = r0 + rr;
#pragma unroll
        for (unsigned k = 0; k < Keys; ++k)
            if (live[k] && P::wanted(v, r, t[k])) P::store(v, r, t[k], out_s[rr][k * kScanThreads + tid]);
    }
}

template <class P, unsigned Rows, unsigned Keys>
__global__ __launch_bounds__(kScanThreads) void tiled_kernel(typename P::View v) {
    tiled_body<P, Rows, Keys>(v);
}

// The admitted tiles other than the incumbent (8, 1): plan() returns only these and (8, 1).
template <class P>
inline void launch(const typename P::View& v, ::strix::attn::index_scan::Tile tile, std::uint64_t keys, unsigned rows,
                   hipStream_t stream) {
    const auto per_block = std::uint64_t{kScanThreads} * tile.keys;
    const dim3 grid(static_cast<unsigned>((keys + per_block - 1U) / per_block), (rows + tile.rows - 1U) / tile.rows);
    const auto is = [&](unsigned r, unsigned k) { return tile.rows == r && tile.keys == k; };
    if (is(8U, 2U)) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tiled_kernel<P, 8U, 2U>), grid, dim3(kScanThreads), 0, stream, v);
    else if (is(16U, 1U)) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tiled_kernel<P, 16U, 1U>), grid, dim3(kScanThreads), 0, stream, v);
    else if (is(16U, 2U)) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tiled_kernel<P, 16U, 2U>), grid, dim3(kScanThreads), 0, stream, v);
    else if (is(32U, 1U)) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tiled_kernel<P, 32U, 1U>), grid, dim3(kScanThreads), 0, stream, v);
    else throw std::logic_error("index scan: tile outside the admitted forms");
}

}  // namespace strix::attn_core::idx_scan
