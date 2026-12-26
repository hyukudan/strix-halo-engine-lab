#pragma once

// Block-diffusion drafter (the DFlash family): the per-element row functors of the device forward (grouped two-tap
// convolution, embedding rows, residual, canonical top-k of the target logits, selector edge scores and greedy path).
// Home: shared (strix::spec::dflash::row_ops), host + device: the device forward (spec/dflash_resident.hpp) launches them
// through core::pointwise::elements, the host test (tests/spec_dflash_rows_tests.cpp) runs the same bodies on the CPU
// against the host reference's order.

#include "dflash_math.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/core/row_index.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/spec/draft/pick_confidence.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/token_sampling_device.hpp"
#include "strix/weight/formats/ggml_exact.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DFLASH_HD __host__ __device__
#else
#define STRIX_DFLASH_HD
#endif

namespace strix::spec::dflash::row_ops {

inline constexpr unsigned kMaxTopK = resident_draft_max_support;
inline constexpr unsigned kTopChunks = 1024U;  // first top-k stage: interleaved chunks per row (coalesced reads)

STRIX_DFLASH_HD inline float negative_infinity() {
    return weight::scalar_float::u2f(0xff800000U);
}

STRIX_DFLASH_HD inline bool finite(float value) {
    return value - value == 0.0F;
}

STRIX_DFLASH_HD inline void reject(unsigned* failure) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicOr(failure, 1U);
#else
    *failure |= 1U;
#endif
}

struct WidenGraphTaps {
    const exec::DraftGraphInput* input;
    float* output;
    unsigned width;
    unsigned* failure;
    [[nodiscard]] static STRIX_DFLASH_HD float value(const exec::DraftGraphInput& input, unsigned width,
                                                      std::size_t i) {
        const auto row = i / width;
        if (row >= input.tap_rows) return 0.0F;
        return row_ops::decode_bf16(input.taps[std::size_t{input.tap_begin} * width + i]);
    }

    STRIX_DFLASH_HD void clear(std::size_t i) const {
        if (i == 0U && input->clear_failure) *failure = 0U;
    }
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        clear(i);
        output[i] = value(*input, width, i);
    }
};

struct WidenRingGraphTaps : WidenGraphTaps {
    unsigned mask;
    core::rows::RowIndex32 index;
    WidenRingGraphTaps(WidenGraphTaps base, unsigned slot_mask, std::size_t elements)
        : WidenGraphTaps(base), mask(slot_mask), index(base.width, elements) {}
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        clear(i);
        const auto [row, column] = index(static_cast<std::uint32_t>(i));
        // Only the source address wraps. Rotary, KV and graph publication keep the absolute tap_begin.
        const auto slot = (input->tap_begin + row) & mask;
        output[i] = row < input->tap_rows
            ? row_ops::decode_bf16(input->taps[std::size_t{slot} * width + column]) : 0.0F;
    }
};

struct WidenRoundTaps {
    const RoundDraftNext* next;
    float* output;
    unsigned rows, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * width;
        const auto lane = i / stride;
        output[i] = WidenGraphTaps::value(next[lane].context, width, i % stride);
    }
};

struct GroupedDeltaConvolutionBlocks {
    GroupedDeltaConvolution<std::uint16_t, true> block;
    unsigned rows, delta_width;

    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto offset = i / stride;
        auto body = block;
        body.input += offset * stride;
        body.delta += offset * rows * delta_width;
        body.output += offset * stride;
        body(i % stride);
    }
};

// Context padding never writes the ring, even across a wrap. A null count
// means every row of the query block is live.
struct StoreIndirectKv {
    const float* keys;
    const float* values;
    std::uint16_t* key_cache;
    std::uint16_t* value_cache;
    const std::uint32_t* first;
    const unsigned* live_rows;
    unsigned width;
    unsigned slots;
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        if (live_rows && row >= *live_rows) return;
        namespace cache = attn::cache_rows;
        const auto dst = cache::row_offset({width, slots}, std::uint64_t{*first} + row) + i % width;
        const auto k = cache::encode(keys[i]);
        const auto v = cache::encode(values[i]);
        key_cache[dst] = k;
        value_cache[dst] = v;
        if (failure && (!cache::finite(keys[i]) || !cache::finite(values[i]) ||
                        !cache::finite(k) || !cache::finite(v))) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            atomicOr(failure, 1U);
#else
            *failure |= 1U;
#endif
        }
    }
};

template <class Row, class Input>
struct AtResidentAnchor {
    Row row;
    const Input* input;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        auto body = row;
        body.anchor = input->anchor;
        body(i);
    }
};

// Canonical order of the top-k: larger value first, then the lower id (-0 == +0; NaN never enters).
STRIX_DFLASH_HD inline bool better(float a, std::uint32_t ia, float b, std::uint32_t ib) {
    return a > b || (a == b && ia < ib);
}

// A descending radix key for the same finite-value order. Signed zeros
// are canonical, and lower IDs sort first inside an equal value bucket.
// Zero is reserved for padding and non-finite candidates.
STRIX_DFLASH_HD inline std::uint64_t rank_key(float value, std::uint32_t id) {
    std::uint32_t bits = weight::scalar_float::f2u(value);
    const auto magnitude = bits & 0x7fffffffU;
    if (magnitude >= 0x7f800000U) return 0U;
    if (magnitude == 0U) bits = 0U;
    const auto ordered = (bits & 0x80000000U) != 0U ? ~bits : bits ^ 0x80000000U;
    return (std::uint64_t{ordered} << 32U) | std::uint64_t{static_cast<std::uint32_t>(~id)};
}

STRIX_DFLASH_HD inline std::uint32_t rank_id(std::uint64_t key) {
    return ~static_cast<std::uint32_t>(key);
}

STRIX_DFLASH_HD inline float rank_value(std::uint64_t key, const float* logits) {
    if (key == 0U) return negative_infinity();
    const auto ordered = static_cast<std::uint32_t>(key >> 32U);
    if (ordered == 0x80000000U) return logits[rank_id(key)];  // signed zero is a rank tie, but payload bits stay intact
    return weight::scalar_float::u2f((ordered & 0x80000000U) != 0U ? ordered ^ 0x80000000U : ~ordered);
}

template <unsigned K>
struct TopList {
    float value[K];
    std::uint32_t id[K];
    STRIX_DFLASH_HD void clear() {
        for (unsigned i = 0; i < K; ++i) {
            value[i] = negative_infinity();
            id[i] = 0xffffffffU;
        }
    }
    STRIX_DFLASH_HD void offer(float v, std::uint32_t token, unsigned k) {
        if (!better(v, token, value[k - 1U], id[k - 1U])) return;
        unsigned at = k - 1U;
        while (at > 0U && better(v, token, value[at - 1U], id[at - 1U])) {
            value[at] = value[at - 1U];
            id[at] = id[at - 1U];
            --at;
        }
        value[at] = v;
        id[at] = token;
    }
};

// Stage 1: thread (row, c) keeps the top-k of logits[row][c + i * kTopChunks] (coalesced across c).
struct TopChunks {
    const float* logits;   // [rows][vocab]
    unsigned vocab, k;
    float* values;         // [rows][kTopChunks][k]
    std::uint32_t* ids;
    unsigned* failure;     // raised on a non-finite logit
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / kTopChunks), chunk = static_cast<unsigned>(i % kTopChunks);
        TopList<kMaxTopK> list;
        list.clear();
        const float* in = logits + std::size_t{row} * vocab;
        bool bad = false;
        for (std::size_t j = chunk; j < vocab; j += kTopChunks) {
            const float v = in[j];
            if (!finite(v)) { bad = true; continue; }
            list.offer(v, static_cast<std::uint32_t>(j), k);
        }
        if (bad) reject(failure);
        const auto base = (std::size_t{row} * kTopChunks + chunk) * k;
        for (unsigned j = 0; j < k; ++j) {
            values[base + j] = list.value[j];
            ids[base + j] = list.id[j];
        }
    }
};

// Merge stage: thread (row, m) merges `fan` consecutive lists of k (row has `lists` lists) into one list of k.
struct MergeTop {
    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned lists, fan, k;
    float* out_values;
    std::uint32_t* out_ids;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto outs = lists / fan;
        const auto row = static_cast<unsigned>(i / outs), m = static_cast<unsigned>(i % outs);
        TopList<kMaxTopK> list;
        list.clear();
        const auto first = (std::size_t{row} * lists + std::size_t{m} * fan) * k;
        for (unsigned j = 0; j < fan * k; ++j) list.offer(in_values[first + j], in_ids[first + j], k);
        const auto base = (std::size_t{row} * outs + m) * k;
        for (unsigned j = 0; j < k; ++j) {
            out_values[base + j] = list.value[j];
            out_ids[base + j] = list.id[j];
        }
    }
};

// The two final levels may keep their four intermediate lists in block-local storage.
struct TopMergeTail {
    static constexpr unsigned fan = 16U;
    static constexpr unsigned inputs = kTopChunks / fan;
    static constexpr unsigned local_lists = inputs / fan;

    [[nodiscard]] static constexpr bool admits(unsigned live_lanes, unsigned rows) noexcept {
        return live_lanes == 1U && rows != 0U && rows <= exec::kResidentDraftVerifyRows;
    }

    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned k;
    float* out_values;
    std::uint32_t* out_ids;

    STRIX_DFLASH_HD void intermediate(std::size_t row, unsigned part, float* values, std::uint32_t* ids) const {
        const auto offset = row * inputs * k;
        MergeTop{in_values + offset, in_ids + offset, inputs, fan, k, values, ids}(part);
    }

    STRIX_DFLASH_HD void finish(std::size_t row, const float* values, const std::uint32_t* ids) const {
        const auto offset = row * k;
        MergeTop{values, ids, local_lists, local_lists, k, out_values + offset, out_ids + offset}(0U);
    }
};

// A top-k list of exactly K entries in canonical order; insertion is fully unrolled so a device thread keeps it in
// registers. Holds the same multiset TopList<kMaxTopK> holds with k == K (padding (-inf, ~0) included).
template <unsigned K>
struct RegTopList {
    static_assert(K >= 1U && K <= kMaxTopK);
    float value[K];
    std::uint32_t id[K];
    STRIX_DFLASH_HD void clear() {
        for (unsigned i = 0; i < K; ++i) {
            value[i] = negative_infinity();
            id[i] = 0xffffffffU;
        }
    }
    STRIX_DFLASH_HD void offer(float v, std::uint32_t token) {
        if (!better(v, token, value[K - 1U], id[K - 1U])) return;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (unsigned i = 0; i < K; ++i) {
            const bool take = better(v, token, value[i], id[i]);
            const float kept_v = take ? value[i] : v;
            const std::uint32_t kept_id = take ? id[i] : token;
            value[i] = take ? v : value[i];
            id[i] = take ? token : id[i];
            v = kept_v;
            token = kept_id;
        }
    }
};

// One-pass top-k (HIP drafter): one workgroup of `threads` per row. Thread t scans logits[row][t + i * threads]
// (coalesced) into a RegTopList<K>, then the workgroup halves the lists through LDS (absorb) until thread 0 holds the
// row's list. `better` is a strict total order over (value, id) with distinct ids, so the k best of a row are unique
// and every merge tree yields them in the same order: the output equals TopChunks + MergeTop bit for bit (ids, value
// bits, tie order, padding) and the failure word is raised on the same non-finite logits.
struct TopOnePass {
    static constexpr unsigned threads = 256U;
    const float* logits;   // [rows][vocab]
    unsigned vocab;
    float* out_values;     // [rows][K]
    std::uint32_t* out_ids;
    unsigned* failure;

    template <unsigned K>
    STRIX_DFLASH_HD void scan(unsigned row, unsigned t, RegTopList<K>& list) const {
        list.clear();
        const float* in = logits + std::size_t{row} * vocab;
        bool bad = false;
        for (std::size_t j = t; j < vocab; j += threads) {
            const float v = in[j];
            if (!finite(v)) { bad = true; continue; }
            list.offer(v, static_cast<std::uint32_t>(j));
        }
        if (bad) reject(failure);
    }

    // Merge a canonical list of K stored at (values, ids) into `list`; stops at the first entry that cannot enter.
    template <unsigned K>
    STRIX_DFLASH_HD static void absorb(RegTopList<K>& list, const float* values, const std::uint32_t* ids) {
        for (unsigned j = 0; j < K; ++j) {
            if (!better(values[j], ids[j], list.value[K - 1U], list.id[K - 1U])) return;
            list.offer(values[j], ids[j]);
        }
    }

    template <unsigned K>
    STRIX_DFLASH_HD static void store(const RegTopList<K>& list, float* values, std::uint32_t* ids) {
        for (unsigned j = 0; j < K; ++j) {
            values[j] = list.value[j];
            ids[j] = list.id[j];
        }
    }
};

#if defined(__HIPCC__)
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void top_merge_tail_kernel(TopMergeTail tail) {
    static_assert(Threads >= TopMergeTail::local_lists);
    // Each lane owns its list until the final reader crosses the block barrier.
    __shared__ float values[TopMergeTail::local_lists * kMaxTopK];
    __shared__ std::uint32_t ids[TopMergeTail::local_lists * kMaxTopK];
    if (threadIdx.x < TopMergeTail::local_lists)
        tail.intermediate(blockIdx.x, threadIdx.x, values, ids);
    __syncthreads();
    if (threadIdx.x == 0U) tail.finish(blockIdx.x, values, ids);
}
#endif

// Every merge level of one row in one block: the same MergeTop calls, in the
// same order, as the three staged merges, so ids and value bits are identical.
struct TopMergeRows {
    static constexpr unsigned fan = TopMergeTail::fan;
    static constexpr unsigned lists = kTopChunks;
    static constexpr unsigned threads = TopMergeTail::inputs;

    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned k;
    float* out_values;
    std::uint32_t* out_ids;

    // Level 1: list `part` of 1024 / 16 into block-local storage.
    STRIX_DFLASH_HD void first(std::size_t row, unsigned part, float* values, std::uint32_t* ids) const {
        const auto offset = row * lists * k;
        MergeTop{in_values + offset, in_ids + offset, lists, fan, k, values, ids}(part);
    }

    // Levels 2 and 3 read the block-local lists of the previous level.
    STRIX_DFLASH_HD void second(unsigned part, const float* values, const std::uint32_t* ids, float* out,
                                std::uint32_t* out_id) const {
        MergeTop{values, ids, threads, fan, k, out, out_id}(part);
    }

    STRIX_DFLASH_HD void finish(std::size_t row, const float* values, const std::uint32_t* ids) const {
        const auto offset = row * k;
        MergeTop{values, ids, TopMergeTail::local_lists, TopMergeTail::local_lists, k, out_values + offset,
                 out_ids + offset}(0U);
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
[[maybe_unused]] static __global__ __launch_bounds__(TopMergeRows::threads) void top_merge_rows_kernel(TopMergeRows merge) {
    __shared__ float level1[TopMergeRows::threads * kMaxTopK];
    __shared__ std::uint32_t level1_ids[TopMergeRows::threads * kMaxTopK];
    __shared__ float level2[TopMergeTail::local_lists * kMaxTopK];
    __shared__ std::uint32_t level2_ids[TopMergeTail::local_lists * kMaxTopK];
    merge.first(blockIdx.x, threadIdx.x, level1, level1_ids);
    __syncthreads();
    if (threadIdx.x < TopMergeTail::local_lists) merge.second(threadIdx.x, level1, level1_ids, level2, level2_ids);
    __syncthreads();
    if (threadIdx.x == 0U) merge.finish(blockIdx.x, level2, level2_ids);
}
#endif

#if defined(__HIPCC__)
// HIP body of STRIX_DFLASH_TOPK_ONEPASS: one launch, one TopOnePass::threads workgroup per proposal row (scan +
// LDS halving merge), replacing TopChunks + TopMergeRows. CUDA runs TopChunks + top_merge_rows_kernel.
template <unsigned K>
__global__ __launch_bounds__(TopOnePass::threads) void top_k_onepass_kernel(TopOnePass pass) {
    constexpr unsigned T = TopOnePass::threads;
    __shared__ float values[T * K];
    __shared__ std::uint32_t ids[T * K];
    const unsigned t = threadIdx.x, row = blockIdx.x;
    RegTopList<K> list;
    pass.scan(row, t, list);
    // Writers [s, 2s) publish, readers [0, s) absorb; a level's writes never touch slots read at an earlier level.
    for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
        if (t >= s && t < 2U * s) TopOnePass::store(list, values + t * K, ids + t * K);
        __syncthreads();
        if (t < s) TopOnePass::absorb(list, values + (t + s) * K, ids + (t + s) * K);
    }
    if (t == 0U) TopOnePass::store(list, pass.out_values + std::size_t{row} * K, pass.out_ids + std::size_t{row} * K);
}

namespace detail {
template <unsigned K>
inline bool launch_top_k_onepass_if(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (k != K) return false;
    top_k_onepass_kernel<K><<<rows, TopOnePass::threads, 0, stream>>>(pass);
    return true;
}

template <unsigned... I>
inline hipError_t launch_top_k_onepass(std::integer_sequence<unsigned, I...>, unsigned k, unsigned rows,
                                       const TopOnePass& pass, hipStream_t stream) {
    const bool launched = (launch_top_k_onepass_if<I + 1U>(k, rows, pass, stream) || ...);
    return launched ? hipGetLastError() : hipErrorInvalidValue;
}
}  // namespace detail

// k in [1, kMaxTopK]; rows proposal rows. Output layout [rows][k] (the 3-stage path's unary_/cand_ layout).
inline hipError_t launch_top_k_onepass(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    return detail::launch_top_k_onepass(std::make_integer_sequence<unsigned, kMaxTopK>{}, k, rows, pass, stream);
}
#endif

// Embedding rows of the block: row 0 the anchor, the others the fill token (BF16 table rows widened).
struct EmbedBlock {
    const std::uint16_t* table;  // [vocab][width] BF16
    std::uint32_t anchor, fill;
    unsigned width;
    float* output;               // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto r = static_cast<unsigned>(i / width), c = static_cast<unsigned>(i % width);
        output[i] = decode_bf16(table[std::size_t{r == 0U ? anchor : fill} * width + c]);
    }
};

// Parameters are in physical pass order. The RNG key belongs to the
// request, so moving a request between slots or passes preserves its draws.
struct LaneInput {
    std::uint32_t anchor, position, count;
    double temperature = 0.0;
    std::uint64_t rng_key = 0U;
    bool argmax = false;
    unsigned slot = 0U;
    // Block rows this lane may store in its ring (StoreIndirectKv live_rows).
    // A padded lane of a fixed-width pass borrows a live lane's slot, so it
    // stores nothing; every other lane stores its whole block.
    unsigned store_rows = ~0U;
};

// One physical lane of a resident round. Lanes at or past the live count
// are padding of a fixed-width pass: no proposals and no ring writes.
[[nodiscard]] STRIX_DFLASH_HD constexpr LaneInput round_lane_input(
    const RoundDraftNext& lane, bool padded, bool live) noexcept {
    const auto count = (padded && !lane.frontier.ready) || !live ? 0U : lane.frontier.depth;
    return {lane.context.anchor, lane.context.frontier, count, 0.0, 0U, false, lane.slot, live ? ~0U : 0U};
}

struct TapSlice {
    const std::uint16_t* taps;
    std::uint16_t* keys;
    std::uint16_t* values;
    unsigned offset, position;
};

// A by-value launch argument; the capacity is the block lane band, so one C64 context batch (one slice per lane, plus
// the slice a chunk boundary splits) widens, rotates and stores in one launch each instead of four.
struct TapBlock {
    static constexpr unsigned capacity = attn::lanes::kMaxPreparedBf16BlockLanes;
    TapSlice slices[capacity];
    unsigned count, rows;

    [[nodiscard]] STRIX_DFLASH_HD const TapSlice& at(unsigned packed_row) const {
        unsigned first = 0U, last = count;
        while (last - first > 1U) {
            const unsigned mid = first + (last - first) / 2U;
            if (slices[mid].offset <= packed_row) first = mid;
            else last = mid;
        }
        return slices[first];
    }
};

struct WidenTapBlock {
    TapBlock block;
    unsigned width;
    float* output;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width) + block.slices[0].offset;
        const auto& slice = block.at(row);
        const auto col = i % width;
        output[std::size_t{row} * width + col] = decode_bf16(slice.taps[std::size_t{row - slice.offset} * width + col]);
    }
};

struct EmbedBlocks {
    EmbedBlock block;
    const LaneInput* lanes;
    unsigned rows;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto lane = i / stride;
        auto body = block;
        body.anchor = lanes[lane].anchor;
        body.output += lane * stride;
        body(i % stride);
    }
};

// A GGML Q8_0 matrix read in place: [rows][width] as width / 32 blocks of 34 bytes per row (FP16 scale, 32 signed
// bytes; value = scale * code, weight::ggml_exact::q8_0_value). A target whose embedding or head is stored this way
// lends the resident bytes instead of a BF16 copy of the table.
struct Q8Rows {
    const std::uint8_t* bytes = nullptr;
    std::uint32_t rows = 0U, width = 0U;

    [[nodiscard]] static constexpr std::uint64_t row_bytes(std::uint32_t width) { return std::uint64_t{width} / 32U * 34U; }
    [[nodiscard]] static constexpr std::uint64_t byte_size(std::uint32_t rows, std::uint32_t width) {
        return std::uint64_t{rows} * row_bytes(width);
    }
    [[nodiscard]] constexpr bool valid() const { return bytes != nullptr && rows != 0U && width != 0U && width % 32U == 0U; }
    [[nodiscard]] STRIX_DFLASH_HD float value(std::uint32_t row, std::uint32_t column) const {
        return weight::ggml_exact::q8_0_value(bytes + std::size_t{row} * (std::size_t{width} / 32U * 34U) +
                                              std::size_t{column / 32U} * 34U, column % 32U);
    }
};

// EmbedBlock over a Q8_0 table: the same rows (row 0 the anchor, the others the fill token), each value the
// table's own decoded value.
struct Q8EmbedBlock {
    Q8Rows table;
    std::uint32_t anchor, fill;
    unsigned width;
    float* output;               // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto r = static_cast<unsigned>(i / width), c = static_cast<unsigned>(i % width);
        output[i] = table.value(r == 0U ? anchor : fill, c);
    }
};

struct Q8EmbedBlocks {
    Q8EmbedBlock block;
    const LaneInput* lanes;
    unsigned rows;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto lane = i / stride;
        auto body = block;
        body.anchor = lanes[lane].anchor;
        body.output += lane * stride;
        body(i % stride);
    }
};

// Raw head logits of `count` hidden rows against a Q8_0 head, one element per token id: logits[row][id] =
// sum over the 32-value blocks, in block order, of scale_b * (sum_c code_c * x_c in column order). An element reads
// its head row once and accumulates every hidden row of the launch from it, so a call streams the table once
// whatever its row count (an element per (row, id) streamed it once per row: 7 passes over a 540 MB head for a
// block of 8). Each (row, id) keeps the statement above, its order and its operand types, so the logits do not
// depend on how the rows are grouped into launches. Launch: head.rows elements; count in [1, kRows] (more rows take
// further launches, q8_head_launches below).
// Every loop bound is a constant: an element always accumulates kRows rows (a row past `count` re-reads the last
// live row and is not stored), so the 32 codes of a block and the kRows chains over them are straight-line code
// with the accumulators in registers. A run-time row count in the inner loop compiles to one waited load per value.
struct Q8HeadRows {
    static constexpr unsigned kRows = 8U;  // hidden rows of one launch: accumulators one element keeps in registers
    Q8Rows head;
    const float* rows;           // [count][head.width]
    float* logits;               // [count][head.rows]
    unsigned count;
    STRIX_DFLASH_HD void operator()(std::size_t id) const {
        const auto* block = head.bytes + id * (std::size_t{head.width} / 32U * 34U);
        const float* x[kRows];
        for (unsigned r = 0U; r < kRows; ++r) x[r] = rows + std::size_t{r < count ? r : count - 1U} * head.width;
        float sum[kRows] = {};
        for (std::uint32_t b = 0U; b < head.width / 32U; ++b, block += 34U) {
            float code[32];
            for (std::uint32_t c = 0U; c < 32U; ++c)
                code[c] = float(block[2U + c] < 128U ? int(block[2U + c]) : int(block[2U + c]) - 256);
            const float scale = weight::ieee_half::decode(weight::ggml_exact::load16(block));
            for (unsigned r = 0U; r < kRows; ++r) {
                const auto* v = x[r] + std::size_t{b} * 32U;
                float part = 0.0F;
                for (std::uint32_t c = 0U; c < 32U; ++c) part += code[c] * v[c];
                sum[r] += scale * part;
            }
        }
        for (unsigned r = 0U; r < kRows; ++r)
            if (r < count) logits[std::size_t{r} * head.rows + id] = sum[r];
    }
};

// The launches of a head call over `count` hidden rows: launch(first_row, rows_of_this_launch), in row order.
template <class Launch>
constexpr void q8_head_launches(unsigned count, Launch&& launch) {
    for (unsigned first = 0U; first < count; first += Q8HeadRows::kRows)
        launch(first, count - first < Q8HeadRows::kRows ? count - first : Q8HeadRows::kRows);
}

// A Q8_0 table as BF16 rows (RNE of each decoded value): the image a BF16-only consumer of the same table reads.
struct Q8RowsToBf16 {
    Q8Rows table;
    std::uint16_t* output;       // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        output[i] = attn::cache_rows::encode(table.value(static_cast<std::uint32_t>(i / table.width),
                                                         static_cast<std::uint32_t>(i % table.width)));
    }
};

// A target table read in place in its checkpoint layout: [rows][width], each row a whole number of blocks. Q8_0 is the
// Q8Rows statement above (the same value function, so a Q8_0 table decodes to the same bits through either view); the
// other formats are the checkpoint's own (weight::ggml_exact) or plain BF16 / FP16 / FP32 elements. A target whose
// embedding or head is stored in any of them lends the resident bytes: no BF16 copy of the table exists.
enum class TableFormat : std::uint8_t { q8_0, q5_1, q4_k, q6_k, bf16, f16, f32 };

// The format of a GGML tensor type id (0 F32, 1 F16, 7 Q5_1, 8 Q8_0, 12 Q4_K, 14 Q6_K, 30 BF16). False: a type this
// view does not read.
[[nodiscard]] constexpr bool table_format_of_ggml(std::uint32_t ggml_type, TableFormat& out) noexcept {
    switch (ggml_type) {
    case 0U: out = TableFormat::f32; return true;
    case 1U: out = TableFormat::f16; return true;
    case 7U: out = TableFormat::q5_1; return true;
    case 8U: out = TableFormat::q8_0; return true;
    case 12U: out = TableFormat::q4_k; return true;
    case 14U: out = TableFormat::q6_k; return true;
    case 30U: out = TableFormat::bf16; return true;
    default: return false;
    }
}
[[nodiscard]] constexpr const char* table_format_name(TableFormat format) noexcept {
    switch (format) {
    case TableFormat::q8_0: return "q8_0";
    case TableFormat::q5_1: return "q5_1";
    case TableFormat::q4_k: return "q4_k";
    case TableFormat::q6_k: return "q6_k";
    case TableFormat::bf16: return "bf16";
    case TableFormat::f16: return "f16";
    case TableFormat::f32: return "f32";
    }
    return "unknown";
}

struct TableRows {
    const std::uint8_t* bytes = nullptr;
    std::uint32_t rows = 0U, width = 0U;
    TableFormat format = TableFormat::q8_0;

    [[nodiscard]] STRIX_DFLASH_HD static constexpr std::uint32_t block_values(TableFormat format) {
        return format == TableFormat::q8_0 || format == TableFormat::q5_1 ? 32U
            : format == TableFormat::q4_k || format == TableFormat::q6_k ? 256U : 1U;
    }
    [[nodiscard]] STRIX_DFLASH_HD static constexpr std::uint32_t block_bytes(TableFormat format) {
        return format == TableFormat::q8_0 ? 34U : format == TableFormat::q5_1 ? 24U
            : format == TableFormat::q4_k ? 144U : format == TableFormat::q6_k ? 210U
            : format == TableFormat::f32 ? 4U : 2U;
    }
    [[nodiscard]] static constexpr std::uint64_t row_bytes(TableFormat format, std::uint32_t width) {
        return std::uint64_t{width} / block_values(format) * block_bytes(format);
    }
    [[nodiscard]] static constexpr std::uint64_t byte_size(TableFormat format, std::uint32_t rows, std::uint32_t width) {
        return std::uint64_t{rows} * row_bytes(format, width);
    }
    [[nodiscard]] constexpr bool valid() const {
        return bytes != nullptr && rows != 0U && width != 0U && width % block_values(format) == 0U;
    }
    [[nodiscard]] constexpr Q8Rows q8() const { return {bytes, rows, width}; }
    [[nodiscard]] STRIX_DFLASH_HD float value(std::uint32_t row, std::uint32_t column) const {
        const std::uint32_t values = block_values(format);
        const auto* block = bytes + std::size_t{row} * (std::size_t{width} / values * block_bytes(format)) +
                            std::size_t{column / values} * block_bytes(format);
        const std::uint32_t at = column % values;
        switch (format) {
        case TableFormat::q8_0: return weight::ggml_exact::q8_0_value(block, at);
        case TableFormat::q5_1: return weight::ggml_exact::q5_1_value(block, at);
        case TableFormat::q4_k: return weight::ggml_exact::q4_k_value(block, at);
        case TableFormat::q6_k: return weight::ggml_exact::q6_k_value(block, at);
        case TableFormat::bf16: return decode_bf16(weight::ggml_exact::load16(block));
        case TableFormat::f16: return weight::ieee_half::decode(weight::ggml_exact::load16(block));
        case TableFormat::f32:
            return weight::scalar_float::u2f(std::uint32_t{block[0]} | (std::uint32_t{block[1]} << 8U) |
                                             (std::uint32_t{block[2]} << 16U) | (std::uint32_t{block[3]} << 24U));
        }
        return 0.0F;
    }
};

// EmbedBlock over a table in its checkpoint layout: row 0 the anchor, the others the fill token, each value the
// table's own decoded value (for Q8_0 the bits of Q8EmbedBlock).
struct TableEmbedBlock {
    TableRows table;
    std::uint32_t anchor, fill;
    unsigned width;
    float* output;               // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto r = static_cast<unsigned>(i / width), c = static_cast<unsigned>(i % width);
        output[i] = table.value(r == 0U ? anchor : fill, c);
    }
};

struct TableEmbedBlocks {
    TableEmbedBlock block;
    const LaneInput* lanes;
    unsigned rows;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.width;
        const auto lane = i / stride;
        auto body = block;
        body.anchor = lanes[lane].anchor;
        body.output += lane * stride;
        body(i % stride);
    }
};

// Raw head logits against a table in a layout other than Q8_0 (Q8HeadRows is the Q8_0 head): logits[row][id] = the sum
// over 32-column groups, in column order, of (sum_c w_c * x_c in column order), w the table's decoded values. As in
// Q8HeadRows an element reads its head row once for every hidden row of the launch (count in [1, kRows]).
struct TableHeadRows {
    static constexpr unsigned kRows = Q8HeadRows::kRows;
    TableRows head;
    const float* rows;           // [count][head.width]
    float* logits;               // [count][head.rows]
    unsigned count;
    STRIX_DFLASH_HD void operator()(std::size_t id) const {
        const float* x[kRows];
        float sum[kRows] = {};
        for (unsigned r = 0U; r < kRows; ++r) x[r] = rows + std::size_t{r < count ? r : count - 1U} * head.width;
        for (std::uint32_t first = 0U; first < head.width; first += 32U) {
            const std::uint32_t take = head.width - first < 32U ? head.width - first : 32U;
            float weights[32];
            for (std::uint32_t c = 0U; c < take; ++c)
                weights[c] = head.value(static_cast<std::uint32_t>(id), first + c);
            for (unsigned r = 0U; r < kRows; ++r) {
                float part = 0.0F;
                for (std::uint32_t c = 0U; c < take; ++c) part += weights[c] * x[r][first + c];
                sum[r] += part;
            }
        }
        for (unsigned r = 0U; r < kRows; ++r)
            if (r < count) logits[std::size_t{r} * head.rows + id] = sum[r];
    }
};

// The candidate ids of a shortlist pass over a head read in place (strix/spec/dflash/shortlist_head.hpp): candidate
// index c < static_rows is id c; index static_rows + t is tail_ids[t] (the control ids, then the hot-rare slots;
// kShortlistNoToken: an empty slot, never scored). Passed by value to the device bodies.
inline constexpr std::uint32_t kShortlistNoToken = 0xffffffffU;
struct ShortlistIds {
    std::uint32_t static_rows = 0U, tail_rows = 0U, vocab = 0U;
    const std::uint32_t* tail_ids = nullptr;   // [tail_rows], distinct ids >= static_rows
    [[nodiscard]] STRIX_DFLASH_HD std::uint32_t candidates() const { return static_rows + tail_rows; }
    [[nodiscard]] STRIX_DFLASH_HD std::uint32_t id(std::size_t candidate) const {
        return candidate < static_rows ? static_cast<std::uint32_t>(candidate) : tail_ids[candidate - static_rows];
    }
};

// The value every logit outside the candidates of a shortlist pass holds: finite (the top-k rejects a non-finite
// logit) and below every score a head can produce (-FLT_MAX).
STRIX_DFLASH_HD inline float shortlist_masked_logit() { return weight::scalar_float::u2f(0xff7fffffU); }

// Element i sets one logit of the plane's non-static columns [static_rows, vocab) of one hidden row to the masked
// value: the plane a shortlist pass then writes its tail candidates into. Launch: count * (vocab - static_rows).
struct MaskShortlistTail {
    float* logits;               // [count][vocab]
    std::uint32_t static_rows, vocab;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const std::size_t span = vocab - static_rows;
        logits[i / span * vocab + static_rows + i % span] = shortlist_masked_logit();
    }
};

// Q8HeadRows over the candidates of a shortlist pass: one element per candidate, the statement, order and operand
// types of Q8HeadRows for that candidate's id, stored at logits[row][id]. A candidate's logit is therefore the bits
// the full Q8_0 head gives the same (row, id); only the ids that are scored differ. Launch: ids.candidates() elements
// after MaskShortlistTail on the same stream.
struct Q8ShortlistHeadRows {
    Q8HeadRows head;             // head.logits is the plane [count][head.head.rows]
    ShortlistIds ids;
    STRIX_DFLASH_HD void operator()(std::size_t candidate) const {
        const std::uint32_t id = ids.id(candidate);
        if (id == kShortlistNoToken || id >= head.head.rows) return;
        head(id);
    }
};
// The same over a table in another layout (TableHeadRows).
struct TableShortlistHeadRows {
    TableHeadRows head;
    ShortlistIds ids;
    STRIX_DFLASH_HD void operator()(std::size_t candidate) const {
        const std::uint32_t id = ids.id(candidate);
        if (id == kShortlistNoToken || id >= head.head.rows) return;
        head(id);
    }
};

// A head that scores row windows into compact buffers (strix/spec/dflash/draft_head.hpp): the two copies that place
// its scores in the logit plane. Element i of ScatterShortlistStatic copies one static score; element i of
// ScatterShortlistTail copies one tail score to its id's column (an empty slot stores nothing). Launches:
// count * static_rows and count * tail_rows elements, after MaskShortlistTail on the same stream.
struct ScatterShortlistStatic {
    const float* scores;         // [count][static_rows]
    float* logits;               // [count][vocab]
    std::uint32_t static_rows, vocab;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        logits[i / static_rows * vocab + i % static_rows] = scores[i];
    }
};
struct ScatterShortlistTail {
    const float* scores;         // [count][ids.tail_rows]
    float* logits;               // [count][ids.vocab]
    ShortlistIds ids;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const std::uint32_t id = ids.tail_ids[i % ids.tail_rows];
        if (id == kShortlistNoToken || id >= ids.vocab) return;
        logits[i / ids.tail_rows * ids.vocab + id] = scores[i];
    }
};

// Tail rows of the candidate ids to rewrite: tail_ids[row] = token (kShortlistNoToken: empty the row). Update is
// {row, token} (shortlist::TailUpdate). Launch: one element per update.
template <class Update>
struct StoreShortlistTailIds {
    const Update* updates;       // [count], distinct rows
    std::uint32_t* tail_ids;
    STRIX_DFLASH_HD void operator()(std::size_t i) const { tail_ids[updates[i].row] = updates[i].token; }
};

// Skip each block's anchor and keep the proposal rows contiguous for the LM head.
struct PackHeadRows {
    const float* blocks;
    float* output;
    unsigned block, depth, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        const auto source = row / depth * block + row % depth + 1U;
        output[i] = blocks[source * width + i % width];
    }
};

// Ragged head rows of a cohort pass: lane l proposes depth(l) rows (its live picks), packed contiguously in lane
// order, so the head and the top-k run over total() rows instead of lanes * depth. A by-value launch argument.
struct RaggedHeadLayout {
    static constexpr unsigned capacity = 64U;  // lanes of one pass
    std::uint16_t first[capacity + 1U];        // lane l's packed rows are [first[l], first[l + 1])
    unsigned lanes;

    [[nodiscard]] STRIX_DFLASH_HD unsigned total() const { return first[lanes]; }
    [[nodiscard]] STRIX_DFLASH_HD unsigned depth(unsigned lane) const {
        return static_cast<unsigned>(first[lane + 1U]) - static_cast<unsigned>(first[lane]);
    }
    // The lane that owns packed row `row` (row < total()).
    [[nodiscard]] STRIX_DFLASH_HD unsigned lane_of(unsigned row) const {
        unsigned lo = 0U, hi = lanes;
        while (hi - lo > 1U) {
            const unsigned mid = lo + (hi - lo) / 2U;
            if (first[mid] <= row) lo = mid;
            else hi = mid;
        }
        return lo;
    }
};

// depths[l] <= max_depth rows per lane. False when the lanes or the rows do not fit the layout.
template <class Depths>
[[nodiscard]] inline bool make_ragged_head_layout(const Depths& depths, unsigned max_depth, RaggedHeadLayout& out) {
    out = {};
    unsigned total = 0U, lane = 0U;
    for (const auto depth : depths) {
        if (lane == RaggedHeadLayout::capacity || depth > max_depth) return false;
        out.first[lane++] = static_cast<std::uint16_t>(total);
        total += static_cast<unsigned>(depth);
        if (total > 0xffffU) return false;
    }
    out.first[lane] = static_cast<std::uint16_t>(total);
    out.lanes = lane;
    return lane != 0U;
}

// PackHeadRows with a depth per lane: packed row r of lane l reads block row r + 1 of that lane's block.
struct PackRaggedHeadRows {
    const float* blocks;
    float* output;
    RaggedHeadLayout layout;
    unsigned block, width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width);
        const auto lane = layout.lane_of(row);
        const auto source = std::size_t{lane} * block + (row - layout.first[lane]) + 1U;
        output[i] = blocks[source * width + i % width];
    }
};

// Per-row records of the packed rows back into the uniform [lane][depth] layout the selector and the paths read.
// Rows past a lane's depth take `fill` (finite scores and a valid id: they are never read as picks).
template <class T>
struct ScatterRaggedRows {
    const T* packed;   // [layout.total()][width]
    T* uniform;        // [lanes][depth][width]
    RaggedHeadLayout layout;
    unsigned depth, width;
    T fill;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width);
        const auto lane = row / depth, step = row % depth;
        uniform[i] = step < layout.depth(lane)
            ? packed[(std::size_t{layout.first[lane]} + step) * width + i % width] : fill;
    }
};

// After the paths of a ragged pass: rows past a lane's depth (its LaneRequest::count) hold pick 0 and confidence 0,
// as BatchPaths writes them for a lane of count 0. The scattered fill rows would otherwise carry the selector's
// probability of a fill candidate (1 / K, or 1 with one candidate). Element i is row i of [lanes][depth].
struct ClearDeadRows {
    std::uint32_t* picks;
    float* confidence;
    RaggedHeadLayout layout;
    unsigned depth;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i);
        if (row % depth < layout.depth(row / depth)) return;
        picks[i] = 0U;
        confidence[i] = 0.0F;
    }
};

struct AddRound {
    float* x;
    const float* branch;
    STRIX_DFLASH_HD void operator()(std::size_t i) const { x[i] = bf16_round(x[i] + branch[i]); }
};

// Selector edge scores s[j][p][c] = cap(unary[j][c] + sum_q pred[prev][q] h[j][q] succ[cand[j][c]][q]),
// prev = the anchor at step 0 (p = 0 only), else cand[j - 1][p].
struct EdgeScores {
    const float* unary;               // [k][K]
    const std::uint32_t* cand;        // [k][K]
    const float* hidden;              // [k][rank]
    const std::uint16_t* pred;        // [vocab][rank] BF16
    const std::uint16_t* succ;        // [vocab][rank] BF16
    std::uint32_t anchor, vocab;
    unsigned K, rank;
    float softcap;
    bool cap_before;
    float* scores;                    // [k][K][K]
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto c = static_cast<unsigned>(i % K), p = static_cast<unsigned>((i / K) % K), j = static_cast<unsigned>(i / (K * K));
        if (j == 0U && p != 0U) {
            scores[i] = negative_infinity();
            return;
        }
        const std::uint32_t prev = j == 0U ? (anchor < vocab ? anchor : vocab - 1U) : cand[std::size_t{j - 1U} * K + p];
        const std::uint32_t next = cand[std::size_t{j} * K + c];
        // A non-finite head row may leave holes in its top-k. Never use the
        // sentinel id (or an invalid predecessor) to address the codebooks.
        if (prev >= vocab || next >= vocab) {
            reject(failure);
            scores[i] = negative_infinity();
            return;
        }
        const std::uint16_t* a = pred + std::size_t{prev} * rank;
        const std::uint16_t* b = succ + std::size_t{next} * rank;
        const float* h = hidden + std::size_t{j} * rank;
        const float dot = ordered_dot(rank, [&](unsigned q) {
            return (decode_bf16(a[q]) * h[q]) * decode_bf16(b[q]);
        });
        float u = unary[std::size_t{j} * K + c];
        if (softcap > 0.0F && cap_before) u = softcap * std::tanh(u / softcap);
        float e = u + dot;
        if (!finite(e)) reject(failure);
        if (softcap > 0.0F && !cap_before) e = softcap * std::tanh(e / softcap);
        scores[i] = e;
    }
};

struct BatchEdgeScores {
    EdgeScores edge;
    const LaneInput* lanes;
    unsigned depth;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto stride = std::size_t{depth} * edge.K * edge.K;
        const auto lane = i / stride;
        const auto first_row = lane * depth;
        auto body = edge;
        body.unary += first_row * body.K;
        body.cand += first_row * body.K;
        body.hidden += first_row * body.rank;
        body.scores += lane * stride;
        body.anchor = lanes[lane].anchor;
        body(i % stride);
    }
};

[[nodiscard]] inline const float* path_score_storage(unsigned selector_rank, bool tail_overlap,
                                                     const float* unary, const float* edges) noexcept {
    return selector_rank == 0U && tail_overlap ? unary : edges;
}

// Greedy path over the edge scores (one thread): the argmax per step from the chosen predecessor (ties: lower index).
// Without a selector (K = 1 candidates per row) it is the per-row argmax.
struct GreedyPath {
    const float* scores;           // [k][K][K]
    const std::uint32_t* cand;     // [k][K]
    unsigned steps, K;
    std::uint32_t* picks;          // [k] token ids
    float* confidence = nullptr;   // optional [k]: softmax of the chosen option over its K edge scores
    STRIX_DFLASH_HD void operator()(std::size_t) const {
        unsigned prev = 0U;
        for (unsigned j = 0; j < steps; ++j) {
            const float* row = scores + (std::size_t{j} * K + (j == 0U ? 0U : prev)) * K;
            unsigned best = 0U;
            for (unsigned c = 1; c < K; ++c)
                if (row[c] > row[best]) best = c;
            prev = best;
            picks[j] = cand[std::size_t{j} * K + best];
            if (confidence) confidence[j] = ::strix::spec::pick_confidence::candidate_confidence(row, K, best);
        }
    }
};

// One logical warp per path. Lane p owns the suffix starting after predecessor p.
// V[j,p] = max_c(edge[j,p,c] + gamma * V[j+1,c]). Strict comparison
// keeps the first column on ties. Gamma zero restores the local selector.
struct ViterbiPath {
    GreedyPath path;
    float gamma = 1.F;
    static constexpr unsigned width = 32, max_steps = 15;

    STRIX_DFLASH_HD void emit(unsigned j, unsigned prev, unsigned best) const {
        path.picks[j] = path.cand[j * path.K + best];
        if (path.confidence) {
            const auto* row = path.scores + (j * path.K + prev) * path.K;
            path.confidence[j] = pick_confidence::candidate_confidence(row, path.K, best);
        }
    }

    STRIX_DFLASH_HD void operator()(std::size_t lane) const {
        const unsigned K = path.K;
        if (gamma == 0.F || K <= 1 || K > width || path.steps > max_steps) {
            if (!lane) path(0);
            return;
        }
        unsigned prev = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        float suffix = 0.F;
        unsigned char choice[max_steps];
        for (unsigned j = path.steps; j-- > 0;) {
            const auto* row = path.scores + (j * K + (lane < K ? lane : 0U)) * K;
            float best = negative_infinity();
            unsigned winner = 0;
            for (unsigned c = 0; c < K; ++c) {
#if defined(__HIP_DEVICE_COMPILE__)
                const float next = __shfl(suffix, static_cast<int>(c), 32);
#else
                const float next = __shfl_sync(0xffffffffU, suffix, static_cast<int>(c));
#endif
                const float value = row[c] + gamma * next;
                if (value > best) { best = value; winner = c; }
            }
            choice[j] = static_cast<unsigned char>(winner);
            suffix = best;
        }
        for (unsigned j = 0; j < path.steps; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
            const unsigned best = __shfl(unsigned(choice[j]), static_cast<int>(prev), 32);
#else
            const unsigned best = __shfl_sync(0xffffffffU, unsigned(choice[j]), static_cast<int>(prev));
#endif
            if (!lane) emit(j, prev, best);
            prev = best;
        }
#else
        if (lane) return;
        float values[2][width]{};
        unsigned choice[max_steps][width]{};
        for (unsigned j = path.steps; j-- > 0;) {
            for (unsigned p = 0; p < K; ++p) {
                const auto* row = path.scores + (j * K + p) * K;
                float best = negative_infinity();
                for (unsigned c = 0; c < K; ++c) {
                    const float value = row[c] + gamma * values[(j + 1) % 2][c];
                    if (value > best) { best = value; choice[j][p] = c; }
                }
                values[j % 2][p] = best;
            }
        }
        for (unsigned j = 0; j < path.steps; ++j) {
            const unsigned best = choice[j][prev];
            emit(j, prev, best);
            prev = best;
        }
#endif
    }
};

// One independent selector path per request. Coupled target verification
// only needs the selected IDs and their confidence for row budgeting.
template <bool Sampled, bool Warp = false>
struct BatchPaths {
    const float* scores;
    const std::uint32_t* candidates;
    const LaneInput* lanes;
    unsigned depth, K, vocabulary;
    std::uint32_t* picks;
    float* confidence;
    unsigned* failure;
    float gamma = 1.F;

    STRIX_DFLASH_HD void operator()(std::size_t index) const {
        const auto lane = Warp ? index / ViterbiPath::width : index;
        const auto thread = Warp ? index % ViterbiPath::width : 0U;
        const auto first = lane * depth;
        const auto* edges = scores + first * K * K;
        const auto* ids = candidates + first * K;
        auto* selected = picks + first;
        auto* claims = confidence + first;
        const auto input = lanes[lane];
        const unsigned count = input.count < depth ? input.count : depth;
        if (count == 0U) {
            if (thread) return;
            for (unsigned row = 0U; row < depth; ++row) {
                selected[row] = 0U;
                claims[row] = 0.0F;
            }
            return;
        }
        bool greedy = !Sampled;  // a non-const flag: the constant template test is no MSVC C4127 under /WX
        greedy = greedy || input.temperature == 0.0 || K == 1U;
        if (greedy) {
            if constexpr (Warp) {
                ViterbiPath{{edges, ids, count, K, selected, claims}, gamma}(thread);
                if (!thread) for (unsigned j = count; j < depth; ++j) {
                    selected[j] = 0U;
                    claims[j] = 0.F;
                }
            } else {
                GreedyPath{edges, ids, depth, K, selected, claims}(0U);
            }
            return;
        }
        if (thread) return;
        unsigned previous = 0U;
        std::uint32_t tokens[kMaxTopK];
        double probabilities[kMaxTopK];
        for (unsigned row = 0; row < count; ++row) {
            const auto offset = std::size_t{row} * K;
            const auto position = std::uint64_t{input.position} + row + 1U;
            const auto draw = speculation_rng_detail::uniform(input.rng_key, position, SpeculationRandomDrawClass::serial_target);
            ResidentTokenDraft draft{};
            previous = sample_compact_draft_row(edges + (offset + previous) * K, ids + offset, K, vocabulary,
                input.temperature, input.argmax, draw, position, tokens, probabilities, draft);
            if (previous == K) {
                reject(failure);
                return;
            }
            selected[row] = draft.token;
            for (unsigned col = 0; col < K; ++col)
                if (tokens[col] == draft.token) claims[row] = static_cast<float>(probabilities[col]);
        }
        for (unsigned row = count; row < depth; ++row) {
            selected[row] = 0U;
            claims[row] = 0.0F;
        }
    }
};

// Sample in selector order, then store the complete q in token order for the
// target's residual search. The chosen column conditions the next edge row.
struct SamplePath {
    const float* scores;            // [steps][K][K]
    const std::uint32_t* candidates; // [steps][K]
    unsigned steps, K, vocabulary;
    double temperature;
    bool coupled, argmax;
    const exec::ResidentDraftVerifyInput* input;
    std::uint32_t* picks;           // [steps]
    std::uint32_t* tokens;          // [steps][K]
    double* probabilities;         // [steps][K]
    ResidentTokenDraftBatch* batch;
    unsigned* failure;

    STRIX_DFLASH_HD void operator()(std::size_t) const {
        *batch = {};
        if (*failure != 0U) return;
        if (steps == 0U || steps >= exec::kResidentDraftVerifyRows || steps >= exec::resident_draft_verify_room(*input) ||
            K == 0U || K > kMaxTopK || !(temperature > 0.0 && temperature - temperature == 0.0)) {
            *failure = 1U;
            return;
        }
        unsigned previous = 0U;
        for (unsigned row = 0U; row < steps; ++row) {
            const auto begin = std::size_t{row} * K;
            const float* edge = scores + (begin + previous) * K;
            const auto position = std::uint64_t{input->frontier} + row + 1U;
            const auto draw = speculation_rng_detail::uniform(input->rng_key, position, coupled ?
                SpeculationRandomDrawClass::serial_target : SpeculationRandomDrawClass::draft_proposal);
            previous = sample_compact_draft_row(edge, candidates + begin, K, vocabulary, temperature, argmax, draw,
                position, tokens + begin, probabilities + begin, batch->rows[row]);
            if (previous == K) {
                *failure = 1U;
                return;
            }
            picks[row] = batch->rows[row].token;
        }
        batch->lease = input->lease;
        batch->count = steps;
    }
};

}  // namespace strix::spec::dflash::row_ops
