#pragma once

// Fused top-k epilogue over a candidate list: one launch scores a proposal row against candidates and keeps the
// top-k without a logit plane. Home: shared (strix::spec::dflash::shortlist), host + device. This file holds the
// epilogue only; it has no arithmetic of its own. The logits come from a score policy.
//
// What the epilogue does
//   - One workgroup of `threads` per (proposal row, candidate segment). Thread t owns the candidate tiles
//     t, t + threads, ... of its segment (a tile is Score::tile contiguous candidate indices), asks the policy for
//     the tile's logits and offers each into a canonical top-k list it holds in registers (row_ops::RegTopList).
//   - The workgroup then plays the lists off pairwise through LDS (the tournament of the one-pass top-k,
//     row_ops::TopOnePass: one barrier per level, no slot is read and written in the same level) until thread 0 holds
//     the list of (row, segment). The only device memory written is the k (value, id) pairs per (row, segment).
//   - TopEpilogue::merge folds the segments of a row (row_ops::MergeTop).
//   - An empty candidate (id kNoToken) is never offered. A non-finite logit is never offered and raises the failure
//     word. A candidate index at or past the segment's end is ignored, whatever the policy wrote for it.
//   - Order: row_ops::better (value descending, then the lower id), a strict total order over distinct ids. The k
//     pairs therefore do not depend on the tile size, the thread a candidate lands on, the segmentation or the merge
//     tree: for any policy the result is the canonical top-k of that policy's logits over the non-empty candidates.
//
// Score policy contract (the drop-in point for the shared LM-head family)
//   struct Score {
//       static constexpr unsigned tile;                   // contiguous candidate indices per call, >= 1
//       std::uint32_t candidates() const;                 // candidate indices are [0, candidates())
//       std::uint32_t id(std::uint32_t index) const;      // token id of a candidate; kNoToken = empty; ids distinct
//       void score_tile(unsigned row, std::uint32_t first, float* values) const;
//           // values[c] = logit(row, candidate first + c) for c < tile with first + c < candidates() and a non-empty
//           // candidate; any other entry may hold anything (the epilogue never reads it as a logit).
//   };
//   A policy is a by-value launch argument and is called from every thread of the workgroup.
//
// What a WMMA (tile GEMM) policy has to bring, and what it may not assume
//   - Candidates are contiguous index ranges, so a 16-candidate tile is 16 consecutive weight rows of one image (the
//     packed shortlist image of shortlist_head_kernel.hpp: the static range in the head table, then the tail image).
//     Tiles of a segment start at multiples of Score::tile from a tile-aligned segment begin.
//   - The call shape here is per thread: one thread asks for one tile of one proposal row. A GEMM that scores a tile
//     for several proposal rows at once, or that a whole wave computes together, needs a kernel body that calls the
//     policy per wave and hands each thread its values; the list, tournament and merge code is reused unchanged
//     (RegTopList::offer, the LDS levels, MergeTop). That kernel body is the family's, not this file's.
//   - The bit statement belongs to the policy. The epilogue is exact for whatever logits it is given, but the logits
//     of a WMMA accumulate are not the scalar reference's (shortlist_head_kernel.hpp: eight fma lanes, fixed tree), so
//     a new policy states its own reduction and brings its own host oracle; results of two policies are not
//     comparable bit for bit.

#include "dflash_rows.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SHORTLIST_EPILOGUE_HD __host__ __device__
#else
#define STRIX_SHORTLIST_EPILOGUE_HD
#endif

namespace strix::spec::dflash::shortlist {

inline constexpr unsigned kEpilogueThreads = 256U;

// Fused score + top-k of a candidate list. One workgroup of kEpilogueThreads per (proposal row, segment).
template <class Score>
struct TopEpilogue {
    static constexpr unsigned threads = kEpilogueThreads;
    static constexpr unsigned tile = Score::tile;
    static_assert(Score::tile >= 1U, "a score tile holds at least one candidate");

    Score score;
    unsigned segments;       // candidate segments per row (>= 1)
    float* out_values;       // [rows][segments][K]
    std::uint32_t* out_ids;
    unsigned* failure;

    struct Span {
        std::uint32_t begin, end;
    };
    // Segment `index` of the candidates: tile-aligned begin, the last segment takes the remainder.
    [[nodiscard]] STRIX_SHORTLIST_EPILOGUE_HD Span segment(unsigned index) const {
        const std::uint32_t total = score.candidates();
        const std::uint32_t share = (total + segments - 1U) / segments;
        const std::uint32_t per = (share + tile - 1U) / tile * tile;
        const std::uint64_t start = std::uint64_t{index} * per;
        const std::uint32_t begin = start < total ? static_cast<std::uint32_t>(start) : total;
        return {begin, total - begin < per ? total : begin + per};
    }

    // Thread t of (row, segment): the tiles t, t + threads, ... of the segment into its register list.
    template <unsigned K>
    STRIX_SHORTLIST_EPILOGUE_HD void scan(unsigned row, unsigned segment_index, unsigned t,
                                           row_ops::RegTopList<K>& list) const {
        list.clear();
        const Span span = segment(segment_index);
        const std::uint32_t tiles = (span.end - span.begin + tile - 1U) / tile;
        float values[Score::tile];
        bool bad = false;
        for (std::uint32_t at = t; at < tiles; at += threads) {
            const std::uint32_t first = span.begin + at * tile;
            score.score_tile(row, first, values);
            for (unsigned c = 0U; c < tile && first + c < span.end; ++c) {
                const std::uint32_t id = score.id(first + c);
                if (id == kNoToken) continue;
                if (!row_ops::finite(values[c])) {
                    bad = true;
                    continue;
                }
                list.offer(values[c], id);
            }
        }
        if (bad) row_ops::reject(failure);
    }

    [[nodiscard]] STRIX_SHORTLIST_EPILOGUE_HD std::size_t out_offset(unsigned row, unsigned segment_index,
                                                                      unsigned k) const {
        return (std::size_t{row} * segments + segment_index) * k;
    }

    // The segments' lists of a row into the row's list (one element per row; identity when segments == 1).
    [[nodiscard]] row_ops::MergeTop merge(unsigned k, float* values, std::uint32_t* ids) const {
        return {out_values, out_ids, segments, segments, k, values, ids};
    }
};

// The workgroup tournament on the host: the lists of threads [s, 2 s) are absorbed by threads [0, s), s halving, as
// the kernel does across its barriers. lists holds kEpilogueThreads entries; entry 0 is the result.
template <unsigned K>
inline void host_tournament(row_ops::RegTopList<K>* lists) {
    for (unsigned s = kEpilogueThreads / 2U; s > 0U; s >>= 1U)
        for (unsigned t = 0U; t < s; ++t)
            row_ops::TopOnePass::absorb(lists[t], lists[t + s].value, lists[t + s].id);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template <unsigned K, class Score>
__global__ __launch_bounds__(kEpilogueThreads) void top_epilogue_kernel(TopEpilogue<Score> top) {
    constexpr unsigned T = kEpilogueThreads;
    __shared__ float values[T * K];
    __shared__ std::uint32_t ids[T * K];
    const unsigned t = threadIdx.x, row = blockIdx.x, segment = blockIdx.y;
    row_ops::RegTopList<K> list;
    top.scan(row, segment, t, list);
    // Writers [s, 2s) publish, readers [0, s) absorb; a level's writes never touch slots read at an earlier level.
    for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
        if (t >= s && t < 2U * s) row_ops::TopOnePass::store(list, values + t * K, ids + t * K);
        __syncthreads();
        if (t < s) row_ops::TopOnePass::absorb(list, values + (t + s) * K, ids + (t + s) * K);
    }
    if (t == 0U) {
        const auto at = top.out_offset(row, segment, K);
        row_ops::TopOnePass::store(list, top.out_values + at, top.out_ids + at);
    }
}

namespace detail {
template <unsigned K, class Score>
inline bool launch_top_epilogue_if(unsigned k, unsigned rows, const TopEpilogue<Score>& top, device::native::Stream stream) {
    if (k != K) return false;
    top_epilogue_kernel<K, Score><<<dim3(rows, top.segments), kEpilogueThreads, 0, stream>>>(top);
    return true;
}

template <class Score, unsigned... I>
inline device::native::Status launch_top_epilogue(std::integer_sequence<unsigned, I...>, unsigned k, unsigned rows,
                                      const TopEpilogue<Score>& top, device::native::Stream stream) {
    const bool launched = (launch_top_epilogue_if<I + 1U, Score>(k, rows, top, stream) || ...);
    return launched ? device::native::take_last_error() : device::native::invalid_value;
}
}  // namespace detail

// k in [1, row_ops::kMaxTopK]. Output layout [rows][top.segments][k]; a caller with segments > 1 runs top.merge
// over `rows` elements afterwards.
template <class Score>
inline device::native::Status launch_top_epilogue(unsigned k, unsigned rows, const TopEpilogue<Score>& top, device::native::Stream stream) {
    if (rows == 0U) return device::native::success;
    if (top.segments == 0U || top.score.candidates() == 0U) return device::native::invalid_value;
    return detail::launch_top_epilogue(std::make_integer_sequence<unsigned, row_ops::kMaxTopK>{}, k, rows, top,
                                       stream);
}
#endif

}  // namespace strix::spec::dflash::shortlist

#undef STRIX_SHORTLIST_EPILOGUE_HD
