#pragma once
// ERNIE 5.5 Flash Preview device MLA selection indexer (model adapter; binds shared families, EXACT).
// == the host indexer of attn_core::select_indexed_rows_reference for the checkpoint contract (statement and order:
// attn_core/fp4_index_rows.hpp): index dim 128, 64 heads (8 kept by the prefill gate), hidden 4096, rope on 32 pairs;
// top 2048 below a window of 128 (index_geometry.hpp).
// Shared families bound: attn_core/fp4_index_rows.hpp (key / query / head-weight preparation, list builder),
// attn_core/group_score_scan.hpp (the exact scan), attn_core/select_radix3.hpp (select_blocks, ratio 1, k 2048).
#include "attn_core/fp4_index_rows.hpp"
#include "ernie/hip/index_geometry.hpp"

namespace strix::ernie::device::idx {

inline constexpr unsigned kDim = 128U, kHidden = 4096U, kRopePairs = 32U;

struct Shape {
    static constexpr unsigned kDim = idx::kDim, kHeads = idx::kHeads, kPrefillHeads = idx::kPrefillHeads,
                              kHidden = idx::kHidden, kRopePairs = idx::kRopePairs;
};
struct Geometry {
    static constexpr unsigned kTopK = idx::kTopK, kListMax = idx::kListMax;
    static constexpr unsigned history(unsigned p) { return idx::history(p); }
    static constexpr unsigned taken(unsigned p) { return idx::taken(p); }
    static constexpr unsigned list_length(unsigned p) { return idx::list_length(p); }
};

namespace fi = attn_core::fp4_index;
using fi::key_kernel, fi::query_kernel, fi::weights_kernel;  // launched as key_kernel<Shape> etc.
using IdList = fi::IdList<Geometry>;

inline hipError_t select_rows(const float* keys, const float* queries, const float* weights, unsigned first, unsigned rows,
                              unsigned stride, float* scores, std::uint32_t* hist0, std::uint32_t* ids,
                              std::uint32_t* counts, hipStream_t stream, bool tensor_scores = false) {
    return fi::select_rows<Shape, Geometry>(keys, queries, weights, first, rows, stride, scores, hist0, ids, counts, stream, tensor_scores);
}

}  // namespace strix::ernie::device::idx
