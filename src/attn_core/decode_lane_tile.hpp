#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/attention_split_plan.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::attn_core {

struct DecodeLaneTile {
    static constexpr unsigned rows = 8U;
    static constexpr unsigned legacy_rows = 4U;

    // Consecutive tiles start at the window head, regardless of where the
    // window sits in the packed image. Replay descriptors may change this on
    // every submission, so derive it from their current lane columns.
    template <class ContinuesWindow>
#if defined(__CUDACC__) || defined(__HIPCC__)
    __device__
#endif
    static constexpr unsigned count(unsigned first, unsigned limit, ContinuesWindow continues_window) {
        if (first >= limit) return 0U;
        unsigned head = first;
        while (head != 0U && continues_window(head)) --head;
        if ((first - head) % rows != 0U) return 0U;
        unsigned count = 1U;
        while (count < rows && count < limit - first && continues_window(first + count)) ++count;
        return count;
    }

    // Existing paged CUDA and HIP tile shapes use fixed launch segments.
    template <unsigned SegmentRows, class ContinuesWindow>
#if defined(__CUDACC__) || defined(__HIPCC__)
    __device__
#endif
    static constexpr unsigned count(unsigned first, unsigned limit, ContinuesWindow continues_window) {
        static_assert(SegmentRows > 0U);
        if (first >= limit) return 0U;
        const unsigned in_segment = first % SegmentRows;
        if (in_segment != 0U && continues_window(first)) return 0U;
        unsigned count = 1U;
        while (count < SegmentRows - in_segment && count < limit - first && continues_window(first + count)) ++count;
        return count;
    }
};

// All shards start at whole-page boundaries in logical position space.
// A row's shard boundaries depend on the cache geometry and its own absolute
// position. The other rows in the tile only affect which CTAs have work.
struct DecodeLaneKeySplit {
    static constexpr unsigned max_splits = 8U;
    static constexpr unsigned min_keys_per_split = 512U;
    static constexpr unsigned page_rows = attn::kv_grouped_rows::page_rows;
    unsigned keys_per_split;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr DecodeLaneKeySplit for_capacity(unsigned slots, unsigned window) {
        const unsigned cap = window != 0U && window < slots ? window : slots;
        // Leave one shard for an unaligned first position (or a tile containing
        // up to three later positions of the same sequence in a sliding window).
        const auto keys = (std::uint64_t{cap} + DecodeLaneTile::legacy_rows + max_splits - 3U) / (max_splits - 1U);
        const auto rounded = static_cast<unsigned>((keys + page_rows - 1U) / page_rows * page_rows);
        return {rounded < min_keys_per_split ? min_keys_per_split : rounded};
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr unsigned shard(unsigned position) const { return position / keys_per_split; }
};

// Small contiguous step programs can fill more SMs by sharing a split grid
// between all rows of a verify window. The device positions size the chunks
// on each replay, with boundaries aligned to complete flash key tiles.
struct DecodeStepKeySplit {
    static constexpr unsigned min_splits = 8U;
    static constexpr unsigned max_splits = 16U;
    static constexpr unsigned key_unit = 128U;
    static constexpr unsigned crossover_keys = 4U * key_unit;

    static constexpr unsigned grid(unsigned kv_heads, unsigned multiprocessors) {
        if (kv_heads == 0U) return 1U;
        const unsigned splits = multiprocessors / kv_heads;
        if (splits < min_splits) return 1U;
        return splits < max_splits ? splits : max_splits;
    }

    static constexpr std::size_t workspace_floats(unsigned rows, unsigned heads, unsigned dim, unsigned splits) {
        // Two header floats per row keep the following float2 records aligned.
        return std::size_t{rows} * (2U + std::size_t{splits} * heads * (dim + 2U));
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr DecodeLaneKeySplit plan(unsigned first, unsigned last, unsigned splits) {
        // A short interval keeps the unsplit reduction and sink handling.
        if (last - first + 1U < crossover_keys) return {~0U};
        return {attn_split::decode_split_interval(first, last, {key_unit, splits, false}).chunk};
    }
};

inline constexpr char kDecodeLaneRows8Env[] = "STRIX_CUDA_DECODE_LANE_ROWS8";
inline constexpr char kDecodeStepSplitEnv[] = "STRIX_SERVE_CUDA_STEP_ATTN_SPLIT";
inline constexpr char kPackedPagedSplitEnv[] = "STRIX_SERVE_PACKED_PAGED_ATTN_SPLIT";

} // namespace strix::attn_core
