#pragma once

#include "dense_wide_scratch.hpp"
#include "lds_barrier.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/core/parse_number.hpp"
// Dense decode projection binding of the shared small-row sweep (gemv_rows_direct.inc) to the shared
// BF16 / Q8_0 chunk decoders (weight_decode.hpp). out[r][o] = sum_k W[o][k] * x[r][k], rows 1..16.
// Epilogue kinds include store, accumulate into FP32, and SiLU(gate) * up over two matrices sharing activation reads.
// Home: shared (core): no model names; qwen35 binds it, Gemma4/Qwen4 can later.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace strix::core {
// Row sweeps of a dense projection. rows <= 16 (decode / verify / draft windows): ONE call of the real count; the bound
// kernel pads to its 1/2/4/8/16 bucket inside, reads pad rows only inside the caller's 16-row scratch and stores only
// rows < count (dense_linear::kernel `nrows`, dense_linear_iu4 `nrows`). Per-row results are bucket-independent, so the
// stored rows are bitwise those of the power-of-two split; the split re-streamed every weight per sweep (Strix 27B IU4
// verify rows 3 / 6 / 7 / 12 = 129 / 133 / 191 / 144 ms vs rows 4 / 8 / 16 = 78 / 85 / 132 ms, hip_dense_dec4).
// rows > 16 (exact wide prefill windows): 16-row sweeps, then the tail split in powers of two so no call rounds a
// logical tail up into storage past the window.
template <class F>
void dense_row_sweeps(unsigned rows, F&& run) {
    if (rows == 0U) return;
    if (rows <= 16U) return static_cast<void>(run(0U, rows));
    unsigned offset = 0;
    for (unsigned tile = 16; tile; tile /= 2)
        while (rows - offset >= tile) {
            run(offset, tile);
            offset += tile;
        }
}


// Host admission for embedding/dense inputs, shared by backend adapters.
inline std::size_t checked_product(std::initializer_list<std::size_t> factors) {
    std::size_t result = 1;
    for (auto n : factors) {
        if (n && result > std::numeric_limits<std::size_t>::max() / n)
            throw std::invalid_argument("allocation size overflow");
        result *= n;
    }
    return result;
}
inline void require_capacity(std::size_t pos, std::size_t rows, std::size_t capacity) {
    if (pos > capacity || rows > capacity - pos)
        throw std::invalid_argument("max_positions exceeded");
}
template <class Token>
void validate_token_ids(const Token* ids, std::size_t count, std::uint32_t vocab) {
    if (count && !ids) throw std::invalid_argument("null token IDs");
    for (std::size_t i = 0; i < count; ++i)
        if (static_cast<std::uint64_t>(ids[i]) >= vocab)
            throw std::invalid_argument("token ID outside vocabulary");
}
} // namespace strix::core

#include "strix/core/rows.hpp"
#include "strix/decode_projection_group.hpp"

namespace strix::core::dense_linear {
// One launch for up to kTightGroupMax projections of one input (decode rows), indexed by the shared projection-group
// table (strix/decode_projection_group.hpp; the backend-neutral rows plan emits the same index per launch). Block b of
// the launch belongs to the projection p with first[p] <= b < first[p + 1] (decode::locate) and runs p's
// single-projection body as its block b - first[p], so every stored value is computed by the same instructions as in
// p's own launch (bitwise equal).
inline constexpr unsigned kTightGroupMax = 6U;  // 6 = the 3-column-role attention prepare (q, relative, sink, gate, k, v) of one layer
using TightBlocks = decode::GroupIndex<kTightGroupMax>;
inline constexpr unsigned kWideTightGroupMax = 16U;

// Member p gets ceil(outputs[p] / block_outputs) blocks. outputs[p] > 0 for p < count, 1 <= count <= kTightGroupMax.
// Returns false (plan untouched) on an empty member, a count outside 1..kTightGroupMax or a block total past 32 bits.
template <unsigned Max>
constexpr bool plan_tight_blocks(const unsigned* outputs, unsigned count, unsigned block_outputs,
                                 decode::GroupIndex<Max>& plan) {
    if (count == 0U || count > Max || block_outputs == 0U) return false;
    decode::GroupIndex<Max> next{};
    for (unsigned p = 0; p < count; ++p) {
        if (outputs[p] == 0U) return false;
        const unsigned blocks = outputs[p] / block_outputs + (outputs[p] % block_outputs != 0U ? 1U : 0U);
        if (blocks > 0xffffffffU - next.first[p]) return false;
        next.first[p + 1U] = next.first[p] + blocks;
    }
    next.count = count;
    plan = next;
    return true;
}

constexpr unsigned tight_output_tile(unsigned rows, bool long_decode = false) {
    return rows == 1U ? 1U : rows <= 8U || long_decode ? 2U : 4U;
}

// Default (finer_buckets): skip every bucket larger than the smallest listed one that still covers live_rows, and try
// buckets 4 and 2 before falling back to one row per block. The legacy {16, 8, 1} list takes the first bucket that
// reaches the wave target, so at 2..8 live rows a wide group ran the 16-row body (8 live rows: twice the FMAs and
// activation loads per weight; Inkling2-mini 8-row verify, attention-prep group of 538 blocks: 241 us against 175 us
// for the one-row sweep of the same group), and a narrow group (1024 outputs, 128 blocks at bucket 8) fell to
// bucket 1, eight row blocks, so its weights were read once per live row (63 us). Same bits at every bucket: each row
// keeps the lane split, the ascending chunk order and the butterfly of the tight body.
constexpr rows::RowGrid plan_bf16_verify_grid(const unsigned* outputs, unsigned count, unsigned live_rows,
                                              unsigned compute_units, bool finer_buckets) {
    if (live_rows == 0U || live_rows > exec::kCohortTableMaxRows) return {};
    const auto shape = [&](unsigned bucket) {
        TightBlocks blocks{};
        const bool valid = plan_tight_blocks(outputs, count, 4U * tight_output_tile(bucket), blocks);
        return rows::RowGridShape{valid ? blocks.first[count] : 0U, bucket};
    };
    const auto target = rows::wave_target(compute_units);
    if (!finer_buckets) {
        const std::array shapes{shape(16U), shape(8U), shape(1U)};
        return rows::row_grid(live_rows, shapes, target);
    }

    const std::array shapes{shape(16U), shape(8U), shape(4U), shape(2U), shape(1U)};
    std::size_t first = 0U;
    while (first + 1U < shapes.size() && shapes[first + 1U].bucket >= live_rows) ++first;
    return rows::row_grid(live_rows, std::span(shapes).subspan(first), target);
}

// A verify group the weight-resident sweep may run (rows::resident_rows_admitted over the 16-output block plan, the
// plan of the 16-row tight tile). Same-input projections share K.
constexpr bool bf16_resident_rows_admitted(const unsigned* outputs, unsigned count, unsigned inputs, unsigned live_rows,
                                           unsigned compute_units) {
    TightBlocks blocks{};
    return live_rows <= exec::kCohortTableMaxRows &&
           plan_tight_blocks(outputs, count, rows::kResidentBlockOutputs, blocks) &&
           rows::resident_rows_admitted(inputs, live_rows, blocks.first[count], compute_units);
}
// Row plan of enqueue_tight_row_chunks (exact prefill windows over a tight view): `chunks` whole 16-row chunks in one
// grid (grid.y = chunk, launches of at most kMaxGridY chunks), then `tail` (0..15) rows in one enqueue_tight_rows call.
// Chunk c covers rows [16 c, 16 c + 16): the rows of the 16-row loop's c-th call.
struct TightRowChunks {
    unsigned chunks = 0;
    unsigned tail = 0;
};
inline constexpr unsigned kTightChunkRows = 16U, kMaxGridY = 65535U;
[[nodiscard]] constexpr TightRowChunks tight_row_chunks(unsigned rows) {
    return {rows / kTightChunkRows, rows % kTightChunkRows};
}
// The chunk grid only for narrow views: a 16-row call of at most kChunkGridMaxBlocks column blocks (<= 1.6 blocks of 128
// threads per CU on a 40-CU device) is latency bound, so batching its chunks fills the device. A wider call already
// fills it; batching its chunks only puts several chunks' 16 input rows in flight at once against the streaming weights
// (measured, ERNIE EXACT 8K rank 0: 256-block views o_proj / fc2 +4..14 % per step, 32..64-block views -5..-27 %), so
// those keep the 16-row loop. Either way the stored bits are the loop's.
inline constexpr unsigned kChunkGridMaxBlocks = 64U;
[[nodiscard]] constexpr bool use_chunk_grid(unsigned column_blocks) { return column_blocks <= kChunkGridMaxBlocks; }

// Independent contiguous projections. X and Y are [group][row][column],
// weights are [group][output][input]. Interleave groups within each sweep,
// keeping exactly the same per-projection row bucket, output tile and tail.
struct TightGroupSweep {
    unsigned count, rows, inputs, outputs;  // widths per member

    [[nodiscard]] constexpr unsigned chunk(unsigned first) const {
        return rows - first < kTightChunkRows ? rows - first : kTightChunkRows;
    }
    [[nodiscard]] constexpr std::size_t offset(unsigned group, unsigned first) const {
        return std::size_t{group} * rows + first;
    }
    [[nodiscard]] constexpr bool eligible(bool long_decode, std::uintptr_t x, std::uintptr_t y) const {
        if (count < 2U || count > kWideTightGroupMax || rows <= kTightChunkRows || !inputs || !outputs || !x || !y ||
            outputs > std::numeric_limits<unsigned>::max() / count) return false;
        // Narrow projections already cover all full chunks in one grid.
        const unsigned block = 4U * tight_output_tile(kTightChunkRows, long_decode);
        if (use_chunk_grid(1U + (outputs - 1U) / block)) return false;
        const auto limit = std::numeric_limits<std::uintptr_t>::max();
        if (inputs > (limit - x) / sizeof(float) / count / rows ||
            outputs > (limit - y) / sizeof(float) / count / rows) return false;
        const auto bytes = std::size_t{count} * rows * sizeof(float);
        return x + bytes * inputs <= y || y + bytes * outputs <= x;
    }
};

// Non-temporal 16-byte BF16 vector loads (load_chunk<true, 16U>) require both base pointer
// and row stride to be 16-byte aligned; views with < 16B alignment fall back to Streaming = false.
[[nodiscard]] constexpr bool bf16_streaming_aligned(std::uintptr_t data, std::size_t row_bytes) noexcept {
    return data != 0U && (data % 16U) == 0U && (row_bytes % 16U) == 0U;
}
[[nodiscard]] inline bool bf16_streaming_aligned(const void* data, std::size_t row_bytes) noexcept {
    return bf16_streaming_aligned(reinterpret_cast<std::uintptr_t>(data), row_bytes);
}
} // namespace strix::core::dense_linear

#if defined(__HIPCC__)
#include "gemv_rows.hpp"
#include "streaming_weight_load.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "weight_decode.hpp"

#include <cstdio>

namespace strix::core::dense_linear {

enum class Epilogue : std::uint8_t { store, silu_mul, store_tight_rows, store_tight_rows_bf16, store_mapped, store_gathered,
                                     store_gathered_bf16, accumulate };

struct View {
    const std::uint8_t* data;
    unsigned inputs, outputs;
    std::size_t row_bytes;
};

[[nodiscard]] inline bool bf16_streaming_aligned(const View& w) noexcept {
    return bf16_streaming_aligned(w.data, w.row_bytes);
}

template <weight_decode::Format Format>
[[nodiscard]] inline bool view_streaming_admitted(const View& w) noexcept {
    if constexpr (Format == weight_decode::Format::bf16) return bf16_streaming_aligned(w);
    else return true;
}

__device__ __forceinline__ float wave_sum32(float v) {
    // Fixed butterfly (xor 16,8,4,2,1): identical bits for every schedule.
#pragma unroll
    for (unsigned m = 16U; m > 0U; m >>= 1U)
        v += ::strix::hip_wave32_dpp::xor32(v, m);
    return v;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }

// 4 waves per block, T outputs per wave. grid = ceil(outputs / (4 * T)). Computes the Rows bucket (x must hold Rows
// rows for the original epilogues). The tight-row variant aliases unused reads to row 0.
// Every variant stores only rows < nrows. store_mapped (Rows 1) runs output o of the launch on weight row ids[o]
// (ids == nullptr: row o) with the same per-output body; it stores the FP32 sum at out[o].
// store_gathered(_bf16) (Rows 4..16, tight tile): live row r < nrows reads input row in_rows[r] of x and stores output row
// out_rows[r] of out; the unused rows alias live row 0 and are not stored. The per-output sum is the tight-row body's.
// Rows per register group of the row sweep (gemv_rows_direct.inc). Every accumulator still visits its elements in the
// same ascending order whatever the grouping, so the bits do not change. The long 16-weight decodes (128-block FP8, MXFP4)
// are hoisted across the groups by the compiler: at 8 and 16 rows the 8-row groups ran out of VGPRs (256, 24-113 spilled,
// 100-456 B of scratch per lane); 4-row groups (and 2 outputs per wave at 16 rows, kTightTile) keep them in registers.
// The other formats keep the incumbent grouping.
template <weight_decode::Format Format>
inline constexpr bool kLongDecode = Format == weight_decode::Format::e4m3_b128 ||
                                    Format == weight_decode::Format::mxfp4_b32 ||
                                    Format == weight_decode::Format::sp2_b32 ||
                                    Format == weight_decode::Format::bf16_band128;
template <weight_decode::Format Format, unsigned Rows, unsigned Streams>
inline constexpr unsigned kRowGroup = kLongDecode<Format> && Rows > 4U ? 4U : Rows > 8U ? (Streams == 2U ? 4U : 8U) : Rows;

struct NoPairStore {};

// Staged: the block is rows::kStagedRowWaves waves and runs the shared staged sweep (activations once per block in LDS,
// gemv_rows_staged.inc) instead of the direct one; same accumulator order, same bits (see rows::staged_row_bucket).
template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep, class PairStore = NoPairStore,
          bool Staged = false, bool Streaming = false>
__device__ __forceinline__ void body(View w, View up, const float* x, float* out, unsigned nrows, unsigned block,
                                     const std::uint32_t* ids = nullptr, const std::uint32_t* in_rows = nullptr,
                                     const std::uint32_t* out_rows = nullptr, PairStore pair_store = {}) {
    constexpr bool paired_store = !std::is_same_v<PairStore, NoPairStore>;
    static_assert(!paired_store || (Rows == 1U && Ep == Epilogue::store_tight_rows));
    constexpr unsigned block_waves = Staged ? core::rows::kStagedRowWaves : 4U;
    const unsigned first = (block * block_waves + threadIdx.x / 32U) * T, lane = threadIdx.x % 32U;
    constexpr bool tight = Ep == Epilogue::store_tight_rows || Ep == Epilogue::store_tight_rows_bf16;
    constexpr bool gather = Ep == Epilogue::store_gathered || Ep == Epilogue::store_gathered_bf16;
    constexpr unsigned Streams = Ep == Epilogue::silu_mul || paired_store ? 2U : 1U;
    const auto inputs = w.inputs, outputs = w.outputs;
#define GEMV_ROWS_WEIGHT_ROW(stream, o)                                                                              \
    (Ep == Epilogue::store_mapped ? w.data + std::size_t(ids ? ids[o] : (o)) * w.row_bytes                          \
     : (stream)                   ? up.data + std::size_t(o) * up.row_bytes                                         \
                                  : w.data + std::size_t(o) * w.row_bytes)
#define GEMV_ROWS_CHUNK weight_decode::Chunk<Format, Streaming>
#define GEMV_ROWS_LOAD_CHUNK(row, start) weight_decode::Chunk<Format, Streaming>(row, start)
#define GEMV_ROWS_LANE_SUM(partial) wave_sum32(partial)
#define GEMV_ROWS_ROW_GROUP (kRowGroup<Format, Rows, Streams>)
#define GEMV_ROWS_INPUT_ROW(row) (gather ? in_rows[(row)] : (tight && (row) != 0U && (row) >= nrows ? 0U : (row)))
#define GEMV_ROWS_STORE(row, o, sa, sb)                                                                             \
    if (lane == 0 && (o) < outputs && (row) < nrows) {                                                              \
        if constexpr (paired_store) pair_store(out, o, sa, sb);                                                     \
        else if constexpr (Ep == Epilogue::accumulate) out[std::size_t(row) * outputs + (o)] += (sa);              \
        else out[std::size_t(gather ? out_rows[(row)] : (row)) * outputs + (o)] =                                   \
            Ep == Epilogue::silu_mul ? silu(sa) * (sb) :                                                            \
            (Ep == Epilogue::store_tight_rows_bf16 || Ep == Epilogue::store_gathered_bf16)                          \
                ? attn::group_indexer::bf16_round(sa) : (sa);                                                       \
    }
    if constexpr (Staged) {
        static_assert(core::rows::staged_row_bucket(Rows) && Rows <= gemv_rows::max_rows && Streams == 1U &&
                      !paired_store && !gather && Ep != Epilogue::store_mapped);
        constexpr unsigned Waves = block_waves, Buffers = 1U;
        static_assert(gemv_rows::stage_bytes(Rows, Buffers) <= gemv_rows::lds_limit);
        __shared__ float4 staged[Buffers][Rows * 4U * 32U];
#include "gemv_rows_staged.inc"
    } else if constexpr (Rows == 1U && T == 1U) {
        // One row, one output per wave: two chunk loads in flight per lane (cold K3072 x 2304 BF16: 84 -> 73 us).
#define GEMV_ROWS_K_UNROLL 2
#include "gemv_rows_direct.inc"
#undef GEMV_ROWS_K_UNROLL
    } else {
#include "gemv_rows_direct.inc"
    }
#undef GEMV_ROWS_WEIGHT_ROW
#undef GEMV_ROWS_CHUNK
#undef GEMV_ROWS_LOAD_CHUNK
#undef GEMV_ROWS_LANE_SUM
#undef GEMV_ROWS_ROW_GROUP
#undef GEMV_ROWS_INPUT_ROW
#undef GEMV_ROWS_STORE
}

template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep>
__global__ void __launch_bounds__(128) kernel(View w, View up, const float* x, float* out, unsigned nrows) {
    body<Rows, T, Format, Ep>(w, up, x, out, nrows, blockIdx.x);
}

// Read-once MALL non-temporal streaming variant of `kernel` for small-batch decode (Rows <= 4, 0 spills):
// avoids evicting MALL-resident KV/activations while preserving exact mangled names of `kernel`.
template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep>
__global__ void __launch_bounds__(128) stream_kernel(View w, View up, const float* x, float* out, unsigned nrows) {
    static_assert(Rows <= 4U, "non-temporal weight streaming is admitted for Rows <= 4");
    body<Rows, T, Format, Ep, NoPairStore, false, true>(w, up, x, out, nrows, blockIdx.x);
}

// Tall form of `kernel` (enqueue_tight_row_chunks): block (x, y) runs the incumbent Rows-row body of column block x on
// the y-th whole Rows-row chunk of the launch. Each chunk is exactly one incumbent Rows-row call (same body, same
// nrows = Rows), only many of them share one grid.
// One decode row, one output per wave, followed by a per-output store tail: the sweep of kernel<1, 1, Format,
// store_tight_rows> (same macros, same .inc, same K unroll: the same sum bits), then lane 0 of output o stores
// v = weight::scalar_float::bf16_round(sum) (the bits of the separate row_transforms::Bf16Round pass, NaN payloads
// included) and hands v to tail.finish(staged, 0, o, v). Tail is any per-channel consumer with the
// moe_core::r1_tail stage / finish contract (e.g. ConvResidualTail: causal short convolution + residual add), so a
// projection followed by a round, a per-channel convolution and an add is one launch instead of four. The wave stages
// its output's tail operands before the sweep (as the R1 tails do), so their latency hides under the weight stream:
// staged after the reduction they cost +1.3 us per launch (gfx1151 trace, 64.0 vs 62.7 us).
template <weight_decode::Format Format, class Tail, bool Streaming = false>
__global__ void __launch_bounds__(128) tail_kernel(View w, const float* x, float* out, Tail tail) {
    constexpr unsigned Rows = 1U, T = 1U, Streams = 1U;
    const unsigned first = blockIdx.x * 4U + threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned nrows = 1U;
    const auto inputs = w.inputs, outputs = w.outputs;
    // Only the owner of a channel reads or writes its tail state, and the admitted footprint is disjoint from `out`,
    // so the early read sees the bytes the late one would. A wave past the last output stages a valid channel unused.
    const auto staged = tail.stage(0U, first < outputs ? first : outputs - 1U);
#define GEMV_ROWS_WEIGHT_ROW(stream, o) (w.data + std::size_t(o) * w.row_bytes)
#define GEMV_ROWS_CHUNK weight_decode::Chunk<Format, Streaming>
#define GEMV_ROWS_LOAD_CHUNK(row, start) weight_decode::Chunk<Format, Streaming>(row, start)
#define GEMV_ROWS_LANE_SUM(partial) wave_sum32(partial)
#define GEMV_ROWS_ROW_GROUP (kRowGroup<Format, Rows, Streams>)
#define GEMV_ROWS_INPUT_ROW(row) ((row) != 0U && (row) >= nrows ? 0U : (row))
#define GEMV_ROWS_STORE(row, o, sa, sb)                                                                              \
    (void)(sb);                                                                                                     \
    if (lane == 0 && (o) < outputs && (row) < nrows) {                                                             \
        const float stored_ = weight::scalar_float::bf16_round(sa);                                                 \
        out[(o)] = stored_;                                                                                         \
        tail.finish(staged, 0U, (o), stored_);                                                                      \
    }
#define GEMV_ROWS_K_UNROLL 2
#include "gemv_rows_direct.inc"
#undef GEMV_ROWS_K_UNROLL
#undef GEMV_ROWS_WEIGHT_ROW
#undef GEMV_ROWS_CHUNK
#undef GEMV_ROWS_LOAD_CHUNK
#undef GEMV_ROWS_LANE_SUM
#undef GEMV_ROWS_ROW_GROUP
#undef GEMV_ROWS_INPUT_ROW
#undef GEMV_ROWS_STORE
    // A tail with a whole-launch consumer (residual_mix::ReadoutTail) runs it after every store of the block; a tail
    // without one compiles to the incumbent kernel.
    if constexpr (requires { tail.block_epilogue(); }) {
        static_assert(Tail::kBlockThreads == 128U);
        tail.block_epilogue();
    }
}

// The caller validates the view (one matrix of a chunk format, aligned input, one live row) and the tail's footprint
// against the input, the weights and `output` (r1_tail::admits plus disjointness from the projection's buffers).
template <weight_decode::Format Format, class Tail>
inline hipError_t enqueue_tight_row_tail(View w, const float* input, float* output, const Tail& tail,
                                         hipStream_t stream) {
    if (strix::core::mall_stream_weights_enabled() && view_streaming_admitted<Format>(w))
        tail_kernel<Format, Tail, true><<<(w.outputs + 3U) / 4U, 128, 0, stream>>>(w, input, output, tail);
    else
        tail_kernel<Format, Tail, false><<<(w.outputs + 3U) / 4U, 128, 0, stream>>>(w, input, output, tail);
    return hipGetLastError();
}

template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep>
__global__ void __launch_bounds__(128) chunk_kernel(View w, const float* x, float* out) {
    const std::size_t first = std::size_t{blockIdx.y} * Rows;
    body<Rows, T, Format, Ep>(w, w, x + first * w.inputs, out + first * w.outputs, Rows, blockIdx.x);
}

// Mapped decode rows (Rows 1, one output per wave): the launch computes *count outputs, output o on weight row ids[o],
// each with the incumbent tight-row body (same lane split and order, so the same bits as the full launch's row ids[o]).
// *count > capacity selects ALL w.outputs rows in order (ids unused). The grid is fixed by the caller and the blocks
// loop over the blocks the count needs, so no host read is needed between producer and launch (graph-capture safe).
// out[o] receives the FP32 sum; it holds max(capacity, w.outputs) floats.
struct MappedRows {
    const std::uint32_t* ids;
    const std::uint32_t* count;
    unsigned capacity;
};

template <weight_decode::Format Format, bool Streaming = false>
__device__ __forceinline__ void mapped_rows_body(View w, const float* x, float* out, MappedRows m) {
    const unsigned count = *m.count;
    const bool all = count > m.capacity;
    if (!all) w.outputs = count;
    const unsigned blocks = (w.outputs + 3U) / 4U;
    for (unsigned block = blockIdx.x; block < blocks; block += gridDim.x)
        body<1U, 1U, Format, Epilogue::store_mapped, NoPairStore, false, Streaming>(
            w, w, x, out, 1U, block, all ? nullptr : m.ids);
}

template <weight_decode::Format Format, bool Streaming = false>
__global__ void __launch_bounds__(128) mapped_rows_kernel(View w, const float* x, float* out, MappedRows m) {
    mapped_rows_body<Format, Streaming>(w, x, out, m);
}

// Projections of one input x in one launch (TightBlocks). Single-matrix epilogues only.
struct TightGroup {
    View w[kTightGroupMax];
    float* out[kTightGroupMax];
    TightBlocks blocks;
};

// The wide form can bind separate tight activation rows for each member (e.g. gathered output groups).
struct WideTightGroup {
    View w[kWideTightGroupMax];
    float* out[kWideTightGroupMax];
    decode::GroupIndex<kWideTightGroupMax> blocks;
    const float* in[kWideTightGroupMax];
};

template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep, class Group, bool Streaming = false>
__global__ void __launch_bounds__(128) grouped_kernel(Group g, const float* x, unsigned nrows) {
    static_assert(Ep != Epilogue::silu_mul, "grouped projections store one matrix each");
    unsigned projection = 0U;
    std::uint32_t block = 0U;
    decode::locate(g.blocks.first, g.blocks.count, blockIdx.x, projection, block);
    if constexpr (requires { g.in; }) x = g.in[projection];
    body<Rows, T, Format, Ep, NoPairStore, false, Streaming>(
        g.w[projection], g.w[projection], x, g.out[projection], nrows, block);
}

// Each (column block, activation bucket) cell runs its own copy of the incumbent tight-row body. PanelMajor only
// changes which workgroup index owns a cell (rows::grid_cell): the buckets of one weight panel become consecutive
// workgroups, so a wide verify reads each panel from DRAM about once instead of once per bucket. Same bits.
// Staged (rows::staged_row_bucket): the cell's block is kStagedRowWaves waves on the shared staged sweep, the same
// 4 x Tile outputs per block (so the same cells), activations read once per block. Same bits.
template <unsigned Rows, unsigned Tile, bool Staged>
inline constexpr unsigned kRowGridThreads = Staged ? core::rows::kStagedRowWaves * 32U : 128U;
// Staged: at least 8 waves per SIMD (<= 192 VGPR), so two 32 KiB-LDS blocks share a CU; the prefetch window would
// otherwise push the 16-row body to 204 VGPR and one block per CU (s_dense2 ISA). Direct: the incumbent bound.
template <bool Staged>
inline constexpr unsigned kRowGridMinWaves = Staged ? 8U : 1U;

template <unsigned Rows, unsigned Tile, Epilogue Ep, bool PanelMajor = false, bool Staged = false,
          bool Streaming = false>
__global__ __launch_bounds__((kRowGridThreads<Rows, Tile, Staged>), (kRowGridMinWaves<Staged>)) void bf16_row_grid_kernel(TightGroup group,
                                                                                         const float* input,
                                                                                         unsigned rows) {
    constexpr unsigned T = Staged ? core::rows::staged_outputs_per_wave(4U * Tile) : Tile;
    static_assert(!Staged || T * core::rows::kStagedRowWaves == 4U * Tile);
    const auto cell = core::rows::grid_cell(blockIdx.x, blockIdx.y, PanelMajor);
    unsigned p;
    std::uint32_t local;
    decode::locate(group.blocks.first, group.blocks.count, cell.column, p, local);
    const auto& w = group.w[p];
    const unsigned first = cell.row_block * Rows;
    const unsigned live = rows - first < Rows ? rows - first : Rows;
    body<Rows, T, weight_decode::Format::bf16, Ep, NoPairStore, Staged, Streaming>(
        w, w, input + std::size_t{first} * w.inputs, group.out[p] + std::size_t{first} * w.outputs, live, local);
}

// Weight-resident form of bf16_row_grid_kernel (rows::resident_rows_admitted): one block per 16-output column block,
// no grid y. Each of the 8 waves loads its 2 outputs' chunks c = lane, lane + 32, ... into registers once and sweeps
// every live row; the rows come through LDS, kResidentStageRows rows x 32 chunks per stage (rows::resident_stage_*),
// double buffered, one barrier per stage. Per (output, row) the sum is the tight body's chain: accumulator +0, chunks
// lane, lane + 32, ... ascending, elements 0..15 ascending, acc = acc + w * x, wave_sum32, same store -> the bits of
// bf16_row_grid_kernel / grouped_kernel / enqueue_tight_rows for every row count (ids do not depend on the width).
// Rows past the live count alias row 0 and are not stored.
// Register budget: 2 blocks of 8 waves per CU (amdgpu_waves_per_eu 8 -> <= 192 VGPR). The packed weights are
// re-declared opaque at each pass so the compiler cannot hoist all MaxChunks x 16 x T converted floats out of the
// row loop (the first build did: 256 VGPR + 240 B scratch, one block per CU, slower than the row grid).
//
// Streamed schedule (Streamed = true, rows::kStreamGroupRows / kStreamRingDepth): the same lanes, chunks, stage layout,
// FMA body and store, in the loop nest row group -> step s ascending -> 8-row pass q (kStreamGroupPasses per group, the
// passes past the live rows are dead: no fetch, no FMA, no store, only the barrier). Only step s's weights are live, in
// a register ring of 2 steps: slot = s % 2 within each group (every group starts on slot 0; with an odd step count the
// slot-1 refill made by the previous group's last step is moved to slot 0 at the group start), so every register index
// is a constant. Stage i of the full sequence uses activation set and LDS buffer q % 2 (passes per
// group even). Order inside stage i, which is what keeps the weight stream in flight under the in-order vmcnt:
// (1) fetch activations of stage i + 2 into set q % 2 (committed at the end of stage i - 1), (2) at q == 0 refill the
// free ring slot with the next global step (issued after (1), so the next wait that has to retire it is the commit of
// stage i + 3's fetch, three stages later; its use is kStreamGroupPasses stages later), (3) FMAs of stage i, (4) commit
// stage i + 1 to LDS buffer (q + 1) % 2, (5) barrier. Per (output, row): +0, chunks lane, lane + 32, ... ascending,
// elements ascending, acc + w * x, wave_sum32, same store: the row-grid bits; the group split never splits a row's chain.
template <Epilogue Ep>
__device__ __attribute__((always_inline)) inline void bf16_streamed_rows_sweep(const View& w, float* const out,
                                                                                const float* input, unsigned rows,
                                                                                unsigned first, float4 (*staged)[core::rows::kResidentStageFloat4]) {
    namespace cr = core::rows;
    constexpr unsigned T = cr::kResidentOutputsPerWave, R = cr::kResidentStageRows, GP = cr::kStreamGroupPasses;
    static_assert(cr::kStreamRingDepth == 2U && GP % 2U == 0U, "constant ring slots and stage parities");
    using Chunk = weight_decode::Chunk<weight_decode::Format::bf16>;
    const unsigned lane = threadIdx.x % 32U;
    const unsigned inputs = w.inputs, outputs = w.outputs, chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
    const unsigned groups = cr::stream_groups(rows);
    const bool valid = first < outputs;
    const auto slot = cr::resident_stage_slot(threadIdx.x);
    const std::uint8_t* weight_row[T];
#pragma unroll
    for (unsigned t = 0; t < T; ++t) weight_row[t] = w.data + std::size_t(min(first + t, outputs - 1U)) * w.row_bytes;

    Chunk ring[2][T]{};
    // Two activation sets as separate float4 locals (the resident sweep's p0..p3 form): an array or a struct of float4
    // is filled by a global -> private memcpy that the compiler leaves in scratch; separate locals are promoted.
    float4 a0p0{}, a0p1{}, a0p2{}, a0p3{}, a1p0{}, a1p1{}, a1p2{}, a1p3{};
    bool a0live = false, a1live = false;
    struct ActSet {
        float4 &p0, &p1, &p2, &p3;
        bool& live;
    };
    const auto act_set = [&]<unsigned Set>() __attribute__((always_inline)) -> ActSet {
        if constexpr (Set == 0U) return ActSet{a0p0, a0p1, a0p2, a0p3, a0live};
        else return ActSet{a1p0, a1p1, a1p2, a1p3, a1live};
    };
    const auto live = [&](cr::StreamStage st) { return cr::stream_stage_live(st, rows); };
    // Loads are unconditional, from a clamped in-bounds address (weight_row is already clamped to the last output, the
    // chunk to the last chunk, the row to row 0): a load under a lane guard (c < chunks) becomes a phi of the loop-carried
    // ring / set registers, and the wait counter pass then retires every load in flight (vmcnt(0)) before the consume.
    // Values loaded for a dead lane / stage are never used: the consume keeps its lane guard and the commit its live flag.
    const unsigned last_chunk = chunks > 0U ? chunks - 1U : 0U;
    const auto fetch_weights = [&]<unsigned Slot>(unsigned step) __attribute__((always_inline)) {
        const unsigned c0 = step * 32U + lane, c = c0 < last_chunk ? c0 : last_chunk;
#pragma unroll
        for (unsigned t = 0; t < T; ++t) ring[Slot][t] = Chunk(weight_row[t], c * 16U);
    };
    const auto fetch_stage = [&]<unsigned Set>(cr::StreamStage st) __attribute__((always_inline)) {
        const ActSet a = act_set.template operator()<Set>();
        const unsigned fc = st.step * 32U + slot.chunk, fr = (st.group * GP + st.pass) * R + slot.row;
        a.live = live(st) && fc < chunks;
        const auto* source = reinterpret_cast<const float4*>(input + std::size_t(fr < rows ? fr : 0U) * inputs +
                                                             std::size_t(fc < last_chunk ? fc : last_chunk) * 16U);
        a.p0 = source[0];
        a.p1 = source[1];
        a.p2 = source[2];
        a.p3 = source[3];
    };
    const auto commit_stage = [&]<unsigned Set>() __attribute__((always_inline)) {
        const ActSet a = act_set.template operator()<Set>();
        if (a.live) {
            float4* stage_out = staged[Set];
            stage_out[cr::resident_stage_index(slot.row, 0U, slot.chunk)] = a.p0;
            stage_out[cr::resident_stage_index(slot.row, 1U, slot.chunk)] = a.p1;
            stage_out[cr::resident_stage_index(slot.row, 2U, slot.chunk)] = a.p2;
            stage_out[cr::resident_stage_index(slot.row, 3U, slot.chunk)] = a.p3;
        }
        a.live = false;
    };

    // Prologue: global step 0 weights, stages 0 and 1 in flight, stage 0 in LDS buffer 0.
    const cr::StreamStage stage0{0U, 0U, 0U, true};
    const cr::StreamStage stage1 = cr::stream_next(stage0, rows, steps);
    fetch_stage.template operator()<0U>(stage0);
    fetch_weights.template operator()<0U>(0U);
    fetch_stage.template operator()<1U>(stage1);
    commit_stage.template operator()<0U>();
    lds_barrier();

    const auto group_body = [&](unsigned group) __attribute__((always_inline)) {
        float acc[T][GP * R] = {};
        // Steps and passes are unrolled as template indices so ring slots, activation sets and LDS buffers are constants.
        // Odd = s % 2 (the step loop runs in pairs from an even step), so ring slots stay constants.
        const auto stage_body = [&]<unsigned Odd, unsigned q>(unsigned s) __attribute__((always_inline)) {
                    const cr::StreamStage at{group, s, q, true};
                    const cr::StreamStage next1 = cr::stream_next(at, rows, steps);
                    const cr::StreamStage next2 = next1.valid ? cr::stream_next(next1, rows, steps) : cr::StreamStage{};
                    // (1) activations two stages ahead into the set this stage already committed.
                    if constexpr (q % 2U == 0U) fetch_stage.template operator()<0U>(next2);
                    else fetch_stage.template operator()<1U>(next2);
                    // (2) the free ring slot takes the next global step (this group's s + 1, or the next group's 0).
                    if constexpr (q == 0U) {
                        constexpr unsigned refill = (Odd + 1U) % 2U;
                        if (s + 1U < steps) fetch_weights.template operator()<refill>(s + 1U);
                        else if (group + 1U < groups) fetch_weights.template operator()<refill>(0U);
                    }
                    // (3) FMAs of this stage (dead passes skip them; wave-uniform).
                    constexpr unsigned use_slot = Odd;
                    if ((group * GP + q) * R < rows) {
#pragma unroll
                        for (unsigned t = 0; t < T; ++t) {
                            auto& c = ring[use_slot][t];
                            asm volatile("" : "+v"(c.a.x), "+v"(c.a.y), "+v"(c.a.z), "+v"(c.a.w), "+v"(c.b.x), "+v"(c.b.y),
                                              "+v"(c.b.z), "+v"(c.b.w));
                        }
                        if (valid && s * 32U + lane < chunks) {
                            const float4* in = staged[q % 2U];
#pragma unroll
                            for (unsigned g = 0; g < 4; ++g) {
                                // Weights of this g decoded once (8 floats), then one staged row at a time (4 floats):
                                // per accumulator the chain is still g ascending, k ascending (same bits); holding all
                                // R rows of x (32 VGPR) is what pushed the ring and activation sets into scratch.
                                float v[T][4];
#pragma unroll
                                for (unsigned t = 0; t < T; ++t) {
#pragma unroll
                                    for (unsigned k = 0; k < 4; ++k) v[t][k] = ring[use_slot][t].at(4U * g + k);
                                }
#pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    const float4 x = in[cr::resident_stage_index(r, g, lane)];
#pragma unroll
                                    for (unsigned k = 0; k < 4; ++k) {
                                        const float in_value = k == 0 ? x.x : k == 1 ? x.y : k == 2 ? x.z : x.w;
#pragma unroll
                                        for (unsigned t = 0; t < T; ++t)
                                            acc[t][q * R + r] = acc[t][q * R + r] + v[t][k] * in_value;
                                    }
                                }
                            }
                        }
                    }
                    // (4) commit stage i + 1 into the other LDS buffer (last read before the previous barrier), (5).
                    if constexpr (q % 2U == 0U) commit_stage.template operator()<1U>();
                    else commit_stage.template operator()<0U>();
                    lds_barrier();
        };
        // One step = GP unrolled stages; steps run as a rolled loop of pairs (code: 2 x GP stage bodies per parity).
        const auto step_body = [&]<unsigned Odd>(unsigned s) __attribute__((always_inline)) {
            [&]<unsigned... Q>(std::integer_sequence<unsigned, Q...>) __attribute__((always_inline)) {
                (stage_body.template operator()<Odd, Q>(s), ...);
            }(std::make_integer_sequence<unsigned, GP>{});
        };
#pragma unroll 1
        for (unsigned s = 0; s < steps; s += 2U) {  // uniform over the block
            step_body.template operator()<0U>(s);
            if (s + 1U < steps) step_body.template operator()<1U>(s + 1U);
        }
        if (valid) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
#pragma unroll
                for (unsigned rr = 0; rr < GP * R; ++rr) {
                    const float sum = wave_sum32(acc[t][rr]);
                    const unsigned row = group * GP * R + rr, o = first + t;
                    if (lane == 0 && o < outputs && row < rows)
                        out[std::size_t(row) * outputs + o] =
                            Ep == Epilogue::store_tight_rows_bf16 ? attn::group_indexer::bf16_round(sum) : sum;
                }
            }
        }
    };
    for (unsigned group = 0; group < groups; ++group) {
        // Every group starts on ring slot 0, so all slot indices are compile-time constants (a runtime choice between two
        // slot parities lets the compiler merge both bodies, the ring indices turn dynamic and the ring goes to scratch).
        // With an odd step count the previous group's last step (even) refilled slot 1 with this group's step 0: move it.
        if (group > 0U && steps % 2U == 1U) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t) ring[0][t] = ring[1][t];
        }
        group_body(group);
    }
}

struct ContiguousDenseRows {
    __device__ unsigned operator()(unsigned row) const { return row; }
};

struct IndexedDenseRows {
    const std::uint32_t* indices;
    __device__ unsigned operator()(unsigned row) const { return indices[row]; }
};

template <unsigned MaxChunks, Epilogue Ep, bool Streamed, class RowLayout>
__device__ __forceinline__ void bf16_resident_rows_body(const TightGroup& group, const float* input, unsigned rows,
    RowLayout layout, float4 (*staged)[core::rows::kResidentStageFloat4]) {
    static_assert(Ep == Epilogue::store_tight_rows || Ep == Epilogue::store_tight_rows_bf16);
    constexpr unsigned Waves = core::rows::kResidentWaves, T = core::rows::kResidentOutputsPerWave, R = core::rows::kResidentStageRows;
    using Chunk = weight_decode::Chunk<weight_decode::Format::bf16>;
    unsigned p;
    std::uint32_t local;
    decode::locate(group.blocks.first, group.blocks.count, blockIdx.x, p, local);
    const auto& w = group.w[p];
    float* const out = group.out[p];
    const unsigned lane = threadIdx.x % 32U, first = (local * Waves + threadIdx.x / 32U) * T;
    const unsigned inputs = w.inputs, outputs = w.outputs, chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
    const unsigned passes = (rows + R - 1U) / R;
    const bool valid = first < outputs;
    if constexpr (Streamed) {
        static_assert(std::is_same_v<RowLayout, ContiguousDenseRows>);
        bf16_streamed_rows_sweep<Ep>(w, out, input, rows, first, staged);
        return;
    }

    Chunk weights[T][MaxChunks]{};
    if (valid) {
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            const auto* row = w.data + std::size_t(min(first + t, outputs - 1U)) * w.row_bytes;
#pragma unroll
            for (unsigned s = 0; s < MaxChunks; ++s)
                if (s * 32U + lane < chunks) weights[t][s] = Chunk(row, (s * 32U + lane) * 16U);
        }
    }
    // A stage is fetched into registers before the current stage's FMAs and stored to LDS after them, so the global
    // latency hides under the compute; the double buffer needs one barrier per stage.
    const auto slot = core::rows::resident_stage_slot(threadIdx.x);
    float4 p0{}, p1{}, p2{}, p3{};
    bool fetched = false;
#define STRIX_RESIDENT_FETCH(PASS, STEP)                                                                              \
    do {                                                                                                              \
        const unsigned fc = (STEP) * 32U + slot.chunk, fr = (PASS) * R + slot.row;                                    \
        fetched = fc < chunks;                                                                                        \
        if (fetched) {                                                                                                \
            const auto* source = reinterpret_cast<const float4*>(input + std::size_t(layout(fr < rows ? fr : 0U)) * inputs + \
                                                                 std::size_t(fc) * 16U);                              \
            p0 = source[0];                                                                                           \
            p1 = source[1];                                                                                           \
            p2 = source[2];                                                                                           \
            p3 = source[3];                                                                                           \
        }                                                                                                             \
    } while (false)
#define STRIX_RESIDENT_COMMIT(BUFFER)                                                                                 \
    do {                                                                                                              \
        if (fetched) {                                                                                                \
            float4* stage_out = staged[(BUFFER)];                                                                     \
            stage_out[core::rows::resident_stage_index(slot.row, 0U, slot.chunk)] = p0;                               \
            stage_out[core::rows::resident_stage_index(slot.row, 1U, slot.chunk)] = p1;                               \
            stage_out[core::rows::resident_stage_index(slot.row, 2U, slot.chunk)] = p2;                               \
            stage_out[core::rows::resident_stage_index(slot.row, 3U, slot.chunk)] = p3;                               \
        }                                                                                                             \
        fetched = false;                                                                                              \
    } while (false)

    STRIX_RESIDENT_FETCH(0U, 0U);
    STRIX_RESIDENT_COMMIT(0U);
    lds_barrier();
    unsigned buffer = 0U;
    for (unsigned pass = 0; pass < passes; ++pass) {
#pragma unroll
        for (unsigned t = 0; t < T; ++t)
#pragma unroll
            for (unsigned s = 0; s < MaxChunks; ++s) {
                auto& c = weights[t][s];
                asm volatile("" : "+v"(c.a.x), "+v"(c.a.y), "+v"(c.a.z), "+v"(c.a.w), "+v"(c.b.x), "+v"(c.b.y),
                                  "+v"(c.b.z), "+v"(c.b.w));
            }
        float acc[T][R] = {};
#pragma unroll
        for (unsigned s = 0; s < MaxChunks; ++s) {
            if (s < steps) {  // uniform over the block
                if (s + 1U < steps) STRIX_RESIDENT_FETCH(pass, s + 1U);
                else if (pass + 1U < passes) STRIX_RESIDENT_FETCH(pass + 1U, 0U);
                if (valid && s * 32U + lane < chunks) {
                    const float4* in = staged[buffer];
#pragma unroll
                    for (unsigned g = 0; g < 4; ++g) {
                        float4 x[R];
#pragma unroll
                        for (unsigned r = 0; r < R; ++r) x[r] = in[core::rows::resident_stage_index(r, g, lane)];
#pragma unroll
                        for (unsigned k = 0; k < 4; ++k) {
#pragma unroll
                            for (unsigned t = 0; t < T; ++t) {
                                const float v = weights[t][s].at(4U * g + k);
#pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    const float in_value = k == 0   ? x[r].x
                                                           : k == 1 ? x[r].y
                                                           : k == 2 ? x[r].z
                                                                    : x[r].w;
                                    acc[t][r] = acc[t][r] + v * in_value;
                                }
                            }
                        }
                    }
                }
                STRIX_RESIDENT_COMMIT(buffer ^ 1U);  // last read before the previous barrier
                lds_barrier();
                buffer ^= 1U;
            }
        }
        if (valid) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
#pragma unroll
                for (unsigned r = 0; r < R; ++r) {
                    const float sum = wave_sum32(acc[t][r]);
                    const unsigned row = pass * R + r, o = first + t;
                    if (lane == 0 && o < outputs && row < rows)
                        out[std::size_t(layout(row)) * outputs + o] =
                            Ep == Epilogue::store_tight_rows_bf16 ? attn::group_indexer::bf16_round(sum) : sum;
                }
            }
        }
    }
#undef STRIX_RESIDENT_FETCH
#undef STRIX_RESIDENT_COMMIT
}

template <unsigned MaxChunks, Epilogue Ep, bool Streamed = false>
__global__ __launch_bounds__(core::rows::kResidentWaves * 32U) __attribute__((amdgpu_waves_per_eu(8)))
void bf16_resident_rows_kernel(TightGroup group, const float* input, unsigned rows) {
    __shared__ float4 staged[2][core::rows::kResidentStageFloat4];
    bf16_resident_rows_body<MaxChunks, Ep, Streamed>(group, input, rows, ContiguousDenseRows{}, staged);
}

template <unsigned MaxChunks, Epilogue Ep>
__global__ __launch_bounds__(core::rows::kResidentWaves * 32U) __attribute__((amdgpu_waves_per_eu(8)))
void bf16_indexed_resident_rows_kernel(TightGroup group, const float* input, unsigned rows, IndexedDenseRows layout) {
    __shared__ float4 staged[2][core::rows::kResidentStageFloat4];
    bf16_resident_rows_body<MaxChunks, Ep, false>(group, input, rows, layout, staged);
}

// Slot rows (MoE experts selected on the device): launch (slot, projection) pairs, one decode row per slot, each with
// the incumbent Rows 1 tight-row body, so every stored value has the bits of its own enqueue_tight_rows call (and of any
// row-bucket launch: per-row results are bucket-independent). Slot s runs the matrix table[p][experts[s]] (a device table
// of per-expert row-image base pointers; every table matrix has the same inputs / outputs / row_bytes) on the input row
// x[s / input_divisor] and stores output row s of out[p]. Grid: (ceil(outputs / 4), slots, projections). The caller keeps
// every expert id < the table size; nothing is read back by the host (graph-capture safe).
inline constexpr unsigned kSlotProjectionsMax = 2U;
struct SlotRows {
    const std::uint8_t* const* table[kSlotProjectionsMax];
    float* out[kSlotProjectionsMax];
    unsigned inputs, outputs, input_divisor;
    std::size_t row_bytes;
};

template <weight_decode::Format Format, bool RoundBf16, bool Streaming = false>
__global__ void __launch_bounds__(128) slot_rows_kernel(SlotRows g, const std::uint32_t* experts, const float* x) {
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    const unsigned slot = blockIdx.y, projection = blockIdx.z;
    const View w{g.table[projection][experts[slot]], g.inputs, g.outputs, g.row_bytes};
    body<1U, 1U, Format, epilogue, NoPairStore, false, Streaming>(
        w, w, x + std::size_t(slot / g.input_divisor) * g.inputs,
        g.out[projection] + std::size_t(slot) * g.outputs, 1U, blockIdx.x);
}

template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_slot_rows(const SlotRows& g, unsigned projections, unsigned slots, const std::uint32_t* experts,
                                    const float* x, hipStream_t stream) {
    if (projections == 0U || projections > kSlotProjectionsMax || slots == 0U || g.input_divisor == 0U || g.outputs == 0U ||
        g.inputs % 16U != 0U)
        return hipErrorInvalidValue;
    if (strix::core::mall_stream_weights_enabled() &&
        (Format != weight_decode::Format::bf16 || (g.row_bytes % 16U) == 0U))
        slot_rows_kernel<Format, RoundBf16, true><<<dim3((g.outputs + 3U) / 4U, slots, projections), 128, 0, stream>>>(g, experts, x);
    else
        slot_rows_kernel<Format, RoundBf16, false><<<dim3((g.outputs + 3U) / 4U, slots, projections), 128, 0, stream>>>(g, experts, x);
    return hipGetLastError();
}

// Outputs per wave. A decode row (Rows 1) runs one output per wave: twice the waves in flight, and every output keeps
// its own chunk / element order, so the bits match any other tile (cold BF16, T2 -> T1: K2304 x 3072 69 -> 63 us).
// The long decodes (kLongDecode) keep 2 outputs per wave at 16 rows: 4 x 16 accumulators plus the hoisted decodes spill.
template <unsigned Rows, weight_decode::Format Format = weight_decode::Format::bf16>
inline constexpr unsigned kTightTile = tight_output_tile(Rows, kLongDecode<Format>);

// Expert-major rows (MoE experts selected on the device, many rows per expert): the same per-output body as slot rows, but one
// launch block computes `Rows` slots of ONE expert at once, so the expert's matrix is decoded once per tile instead of once
// per slot. `tiles` is a CSR by expert built on the device (moe_core/expert_rows_plan.hpp): tile t = experts[t], assignments
// [begins[t], begins[t] + min(Rows, offsets[expert + 1] - begins[t])); assignment a = (rows[a], slots[a]); its flat slot is
// rows[a] * top_k + slots[a]. The tile row for slot f reads x row f / input_divisor and stores out[p] row f. Every stored value
// is the tight-row body's (lane split 32, ascending chunk16, butterfly), so it equals the slot-rows value of the same slot
// whatever tile it lands in. The grid is fixed (the blocks loop over the live tiles, read on the device): no host read.
struct ExpertTiles {
    const std::uint32_t *offsets, *experts, *begins, *rows, *slots, *tile_count;
};
struct ExpertRows {
    const std::uint8_t* const* table[kSlotProjectionsMax];
    float* out[kSlotProjectionsMax];
    unsigned inputs, outputs, input_divisor, top_k, projections;
    std::size_t row_bytes;
    ExpertTiles tiles;
};

template <unsigned Rows, weight_decode::Format Format, bool RoundBf16>
__global__ void __launch_bounds__(128) expert_rows_kernel(ExpertRows g, const float* x) {
    static_assert(Rows == 4U || Rows == 8U || Rows == 16U, "expert tiles are 4, 8 or 16 rows");
    constexpr unsigned tile_outputs = kTightTile<Rows, Format>, block_outputs = 4U * tile_outputs;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_gathered_bf16 : Epilogue::store_gathered;
    const unsigned blocks = (g.outputs + block_outputs - 1U) / block_outputs;
    const std::size_t per_tile = std::size_t(blocks) * g.projections;
    const std::size_t items = std::size_t(*g.tiles.tile_count) * per_tile;
    for (std::size_t item = blockIdx.x; item < items; item += gridDim.x) {
        const unsigned tile = static_cast<unsigned>(item / per_tile);
        const unsigned within = static_cast<unsigned>(item % per_tile);
        const unsigned projection = within / blocks, block = within % blocks;
        const unsigned expert = g.tiles.experts[tile], begin = g.tiles.begins[tile];
        const unsigned left = g.tiles.offsets[expert + 1U] - begin, count = left < Rows ? left : Rows;
        std::uint32_t in_rows[Rows], out_rows[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const unsigned a = begin + (r < count ? r : 0U);
            const unsigned flat = g.tiles.rows[a] * g.top_k + g.tiles.slots[a];
            out_rows[r] = flat;
            in_rows[r] = flat / g.input_divisor;
        }
        const View w{g.table[projection][expert], g.inputs, g.outputs, g.row_bytes};
        body<Rows, tile_outputs, Format, epilogue>(
            w, w, x, g.out[projection], count, block, nullptr, in_rows, out_rows);
    }
}

template <unsigned Rows, weight_decode::Format Format, bool RoundBf16>
__global__ void __launch_bounds__(128) stream_expert_rows_kernel(ExpertRows g, const float* x) {
    static_assert(Rows == 4U, "non-temporal expert weight streaming is admitted for Rows == 4");
    constexpr unsigned tile_outputs = kTightTile<Rows, Format>, block_outputs = 4U * tile_outputs;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_gathered_bf16 : Epilogue::store_gathered;
    const unsigned blocks = (g.outputs + block_outputs - 1U) / block_outputs;
    const std::size_t per_tile = std::size_t(blocks) * g.projections;
    const std::size_t items = std::size_t(*g.tiles.tile_count) * per_tile;
    for (std::size_t item = blockIdx.x; item < items; item += gridDim.x) {
        const unsigned tile = static_cast<unsigned>(item / per_tile);
        const unsigned within = static_cast<unsigned>(item % per_tile);
        const unsigned projection = within / blocks, block = within % blocks;
        const unsigned expert = g.tiles.experts[tile], begin = g.tiles.begins[tile];
        const unsigned left = g.tiles.offsets[expert + 1U] - begin, count = left < Rows ? left : Rows;
        std::uint32_t in_rows[Rows], out_rows[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const unsigned a = begin + (r < count ? r : 0U);
            const unsigned flat = g.tiles.rows[a] * g.top_k + g.tiles.slots[a];
            out_rows[r] = flat;
            in_rows[r] = flat / g.input_divisor;
        }
        const View w{g.table[projection][expert], g.inputs, g.outputs, g.row_bytes};
        body<Rows, tile_outputs, Format, epilogue, NoPairStore, false, true>(
            w, w, x, g.out[projection], count, block, nullptr, in_rows, out_rows);
    }
}

// rows_per_tile = Rows of the plan's tiles (4, 8 or 16; the plan's cap must be the same). tile_bound = the plan's tile capacity.
template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_expert_rows(const ExpertRows& g, unsigned rows_per_tile, unsigned tile_bound, const float* x,
                                      hipStream_t stream) {
    if (g.projections == 0U || g.projections > kSlotProjectionsMax || tile_bound == 0U || g.input_divisor == 0U ||
        g.outputs == 0U || g.top_k == 0U || g.inputs % 16U != 0U)
        return hipErrorInvalidValue;
    const unsigned block_outputs = 4U * (rows_per_tile == 16U ? kTightTile<16U, Format> : 2U);
    const std::uint64_t bound = std::uint64_t{tile_bound} * ((g.outputs + block_outputs - 1U) / block_outputs) * g.projections;
    const unsigned grid = static_cast<unsigned>(bound < 8192U ? bound : 8192U);
    switch (rows_per_tile) {
    case 4U:
        if (strix::core::mall_stream_weights_enabled() &&
            (Format != weight_decode::Format::bf16 || (g.row_bytes % 16U) == 0U))
            stream_expert_rows_kernel<4U, Format, RoundBf16><<<grid, 128, 0, stream>>>(g, x);
        else
            expert_rows_kernel<4U, Format, RoundBf16><<<grid, 128, 0, stream>>>(g, x);
        break;
    case 8U: expert_rows_kernel<8U, Format, RoundBf16><<<grid, 128, 0, stream>>>(g, x); break;
    case 16U: expert_rows_kernel<16U, Format, RoundBf16><<<grid, 128, 0, stream>>>(g, x); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

template <bool RoundBf16 = false>
inline hipError_t enqueue_routed_rows(weight_decode::Format format, const ExpertRows& g, unsigned rows_per_tile,
                                      unsigned tile_bound, unsigned slots, const std::uint32_t* ids, const float* x,
                                      hipStream_t stream) {
    const auto run = [&]<weight_decode::Format F>() {
        if (g.inputs == 0U || g.inputs % weight_decode::block_elements(F) != 0U ||
            g.row_bytes != weight_decode::row_bytes(F, g.inputs)) return hipErrorInvalidValue;
        if (rows_per_tile != 0U) return enqueue_expert_rows<F, RoundBf16>(g, rows_per_tile, tile_bound, x, stream);
        const SlotRows by_slot{{g.table[0], g.table[1]}, {g.out[0], g.out[1]}, g.inputs, g.outputs, g.input_divisor, g.row_bytes};
        return enqueue_slot_rows<F, RoundBf16>(by_slot, g.projections, slots, ids, x, stream);
    };
    switch (format) {
    case weight_decode::Format::mxfp4_b32: return run.template operator()<weight_decode::Format::mxfp4_b32>();
    case weight_decode::Format::sp2_b32: return run.template operator()<weight_decode::Format::sp2_b32>();
    default: return hipErrorInvalidValue;
    }
}

// Any chunk format (weight_decode.hpp): w.row_bytes is the format's row image (weight_decode::row_bytes).
template <unsigned Rows, weight_decode::Format Format, bool RoundBf16 = false>
inline void launch_tight_rows(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    constexpr unsigned tile = kTightTile<Rows, Format>;
    constexpr unsigned block_outputs = 4U * tile;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    const unsigned blocks = (w.outputs + block_outputs - 1U) / block_outputs;
    if constexpr (Rows <= 4U) {
        if (strix::core::mall_stream_weights_enabled() && view_streaming_admitted<Format>(w)) {
            stream_kernel<Rows, tile, Format, epilogue><<<blocks, 128, 0, stream>>>(w, w, input, output, rows);
            return;
        }
    }
    kernel<Rows, tile, Format, epilogue><<<blocks, 128, 0, stream>>>(w, w, input, output, rows);
}

template <unsigned Rows, bool RoundBf16 = false>
inline void launch_bf16_tight_rows(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    launch_tight_rows<Rows, weight_decode::Format::bf16, RoundBf16>(w, input, output, rows, stream);
}

// STRIX_HIP_DENSE_STAGED_ROWS=1: BF16 row-grid buckets of 8..16 rows run the shared staged sweep (rows::staged_row_bucket):
// activations once per block in LDS instead of once per wave. Default OFF until the C1/C8/C32/C64 A/B; EXACT (same
// accumulator order, same bits at every width). One startup receipt on first use.
inline bool dense_staged_rows_enabled() {
    static const bool enabled = [] {
        const bool on = ::strix::env_flag_default_off("STRIX_HIP_DENSE_STAGED_ROWS");
        std::fprintf(stderr, "strix-hip-dense-row-grid-schedule/v1 schedule=%s buckets=8..16 waves=%u class=exact\n",
                     on ? "staged" : "direct", static_cast<unsigned>(core::rows::kStagedRowWaves));
        return on;
    }();
    return enabled;
}

template <unsigned Rows, bool RoundBf16 = false, bool RowGrid = false>
inline hipError_t launch_bf16_tight_rows_group(const View* w, float* const* output, unsigned count,
                                               const float* input, unsigned rows, hipStream_t stream,
                                               bool panel_major = false) {
    constexpr unsigned tile = kTightTile<Rows>;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    if (count == 0U || count > kTightGroupMax) return hipErrorInvalidValue;
    TightGroup group{};
    unsigned outputs[kTightGroupMax]{};
    bool views_aligned = true;
    for (unsigned p = 0; p < count; ++p) {
        group.w[p] = w[p];
        group.out[p] = output[p];
        outputs[p] = w[p].outputs;
        views_aligned = views_aligned && bf16_streaming_aligned(w[p]);
    }
    if (!plan_tight_blocks(outputs, count, 4U * tile, group.blocks)) return hipErrorInvalidValue;
    if constexpr (RowGrid) {
        const auto grid = core::rows::row_grid(rows, group.blocks.total(), Rows, Rows);
        if (grid.row_blocks == 0U || grid.row_blocks > kMaxGridY) return hipErrorInvalidValue;
        const auto columns = static_cast<std::uint32_t>(group.blocks.total());
        const bool panel = panel_major && grid.row_blocks > 1U && columns <= kMaxGridY;
        const bool stream_weights =
            Rows <= 4U && grid.row_blocks == 1U && views_aligned && strix::core::mall_stream_weights_enabled();
        const auto launch = [&]<bool PanelMajor, bool Staged>() {
            const auto dims = core::rows::cell_grid(columns, grid.row_blocks, PanelMajor);
            if constexpr (Rows <= 4U) {
                if (stream_weights) {
                    bf16_row_grid_kernel<Rows, tile, epilogue, PanelMajor, Staged, true>
                        <<<dim3(dims.x, dims.y), kRowGridThreads<Rows, tile, Staged>, 0, stream>>>(group, input, rows);
                    return;
                }
            }
            bf16_row_grid_kernel<Rows, tile, epilogue, PanelMajor, Staged, false>
                <<<dim3(dims.x, dims.y), kRowGridThreads<Rows, tile, Staged>, 0, stream>>>(group, input, rows);
        };
        bool staged = false;
        if constexpr (core::rows::staged_row_bucket(Rows)) staged = dense_staged_rows_enabled();
        if (staged) {
            if constexpr (core::rows::staged_row_bucket(Rows)) {
                if (panel) launch.template operator()<true, true>();
                else launch.template operator()<false, true>();
            }
        } else if (panel) {
            launch.template operator()<true, false>();
        } else {
            launch.template operator()<false, false>();
        }
    } else {
        if constexpr (Rows <= 4U) {
            if (views_aligned && strix::core::mall_stream_weights_enabled()) {
                grouped_kernel<Rows, tile, weight_decode::Format::bf16, epilogue, TightGroup, true>
                    <<<group.blocks.first[count], 128, 0, stream>>>(group, input, rows);
                return hipGetLastError();
            }
        }
        grouped_kernel<Rows, tile, weight_decode::Format::bf16, epilogue, TightGroup, false>
            <<<group.blocks.first[count], 128, 0, stream>>>(group, input, rows);
    }
    return hipGetLastError();
}

// Wide BF16 verify schedule switches (rows::wide_dense_schedule), read once, one startup receipt on first use.
// STRIX_HIP_DENSE_RESIDENT_ROWS: 0 (default) row grid; 1 weight-resident sweep (weights once per launch, rocprofv3 on
// gfx1151: the row grid's FETCH_SIZE is the matrix times its row blocks); 2 streamed ring sweep (weights once per
// 32-row group, kept in flight under the stage FMAs). STRIX_HIP_DENSE_PANEL_MAJOR=1: row-grid launches of a matrix
// group larger than the last-level cache at 2..4 row blocks dispatch panel-major. All EXACT: the bits of the row grid
// at every width. Default OFF until the C1/C8/C32/C64 A/B.
inline constexpr std::uint64_t kHipLastLevelCacheBytes = 32ULL << 20U;  // gfx1151 MALL (Infinity Cache)
struct DenseWideSwitches {
    std::uint32_t sweep = 0;
    bool panel = false;
};
inline const DenseWideSwitches& dense_wide_switches() {
    static const DenseWideSwitches switches = [] {
        DenseWideSwitches s{};
        s.sweep = static_cast<std::uint32_t>(::strix::env_choice("STRIX_HIP_DENSE_RESIDENT_ROWS", 0U, {"0", "1", "2"}));
        s.panel = ::strix::env_flag_default_off("STRIX_HIP_DENSE_PANEL_MAJOR");
        std::fprintf(stderr,
                     "strix-hip-dense-wide-schedule/v1 sweep=%s panel=%s min_rows=%u max_k=%u waves=%u "
                     "outputs_per_wave=%u stage_rows=%u ring=%u group_rows=%u cache_mib=%u class=exact\n",
                     s.sweep == 2U ? "streamed" : s.sweep == 1U ? "resident" : "row-grid", s.panel ? "mall" : "off",
                     static_cast<unsigned>(core::rows::kResidentMinRows),
                     static_cast<unsigned>(core::rows::kResidentMaxChunksPerLane * 32U * 16U),
                     static_cast<unsigned>(core::rows::kResidentWaves),
                     static_cast<unsigned>(core::rows::kResidentOutputsPerWave),
                     static_cast<unsigned>(core::rows::kResidentStageRows),
                     static_cast<unsigned>(core::rows::kStreamRingDepth),
                     static_cast<unsigned>(core::rows::kStreamGroupRows),
                     static_cast<unsigned>(kHipLastLevelCacheBytes >> 20U));
        return s;
    }();
    return switches;
}

// The shape the shared planner sees for one verify group (host constexpr; tests replay it).
constexpr core::rows::WideShape bf16_wide_shape(const View* weights, unsigned count, unsigned rows, unsigned compute_units,
                                                unsigned row_blocks) {
    core::rows::WideShape s{};
    s.inputs = weights[0].inputs;
    s.rows = rows;
    s.units = compute_units;
    s.row_blocks = row_blocks;
    s.cache_bytes = kHipLastLevelCacheBytes;
    unsigned columns[kTightGroupMax]{};
    for (unsigned p = 0; p < count; ++p) {
        columns[p] = weights[p].outputs;
        s.same_inputs = s.same_inputs && weights[p].inputs == weights[0].inputs;
        s.weight_bytes += std::uint64_t{weights[p].outputs} * weights[p].row_bytes;
    }
    TightBlocks blocks{};
    s.column_blocks = rows <= exec::kCohortTableMaxRows &&
                              plan_tight_blocks(columns, count, core::rows::kResidentBlockOutputs, blocks)
                          ? blocks.first[count]
                          : 0U;
    return s;
}

template <bool RoundBf16, class RowLayout = ContiguousDenseRows>
inline hipError_t launch_bf16_resident_rows(const View* w, float* const* output, unsigned count, const float* input,
                                            unsigned rows, hipStream_t stream, bool streamed = false,
                                            RowLayout layout = {}) {
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    TightGroup group{};
    unsigned outputs[kTightGroupMax]{};
    for (unsigned p = 0; p < count; ++p) {
        group.w[p] = w[p];
        group.out[p] = output[p];
        outputs[p] = w[p].outputs;
    }
    if (!plan_tight_blocks(outputs, count, core::rows::kResidentBlockOutputs, group.blocks)) return hipErrorInvalidValue;
    // Registers hold only the chunks a lane can own: 5 per lane up to K 2560 (Inkling K 2304), 6 up to K 3072.
    const dim3 grid(group.blocks.first[count]), block(core::rows::kResidentWaves * 32U);
    constexpr unsigned narrow = core::rows::kResidentMaxChunksPerLane - 1U, wide = core::rows::kResidentMaxChunksPerLane;
    const bool fits_narrow = core::rows::resident_chunks_per_lane(w[0].inputs) <= narrow;
    const auto launch = [&]<unsigned Chunks> {
        if constexpr (std::is_same_v<RowLayout, ContiguousDenseRows>)
            bf16_resident_rows_kernel<Chunks, epilogue><<<grid, block, 0, stream>>>(group, input, rows);
        else
            bf16_indexed_resident_rows_kernel<Chunks, epilogue><<<grid, block, 0, stream>>>(group, input, rows, layout);
    };
    if constexpr (std::is_same_v<RowLayout, ContiguousDenseRows>) {
        if (streamed) {  // one ring instantiation covers every admitted K
            bf16_resident_rows_kernel<wide, epilogue, true><<<grid, block, 0, stream>>>(group, input, rows);
            return hipGetLastError();
        }
    }
    if (fits_narrow) launch.template operator()<narrow>();
    else launch.template operator()<wide>();
    return hipGetLastError();
}

// Device indices are a unique subset of the caller's activation rows, in the
// same layout on input and output. One call owns one stage image and sweeps it
// once across that image's rows. Admission is the tight BF16 arithmetic only.
template <bool RoundBf16>
inline hipError_t enqueue_bf16_indexed_resident_rows(const View* weights, float* const* outputs, unsigned count,
                                                    const float* input, unsigned rows, const std::uint32_t* indices,
                                                    hipStream_t stream) {
    if (!weights || !outputs || !input || reinterpret_cast<std::uintptr_t>(input) % alignof(float4) != 0U || !indices ||
        count == 0U || count > kTightGroupMax || rows == 0U || rows > exec::kCohortTableMaxRows)
        return hipErrorInvalidValue;
    const unsigned width = weights[0].inputs;
    if (width == 0U || width % 16U != 0U || core::rows::resident_chunks_per_lane(width) > core::rows::kResidentMaxChunksPerLane)
        return hipErrorInvalidValue;
    for (unsigned p = 0; p < count; ++p) {
        const auto& weight = weights[p];
        if (!weight.data || !outputs[p] || weight.inputs != width || weight.row_bytes < std::size_t{width} * sizeof(std::uint16_t) ||
            reinterpret_cast<std::uintptr_t>(weight.data) % 16U != 0U || weight.row_bytes % 16U != 0U)
            return hipErrorInvalidValue;
    }
    return launch_bf16_resident_rows<RoundBf16>(weights, outputs, count, input, rows, stream, false, IndexedDenseRows{indices});
}

// A verify pass uses the incumbent tight BF16 reduction across row buckets.
template <bool RoundBf16>
inline hipError_t enqueue_bf16_verify_rows_group(const View* weights, float* const* outputs, unsigned count,
                                                const float* input, unsigned rows, unsigned compute_units,
                                                hipStream_t stream, bool finer_buckets = true) {
    if (count == 0U || count > kTightGroupMax || rows == 0U || rows > exec::kCohortTableMaxRows)
        return hipErrorInvalidValue;
    unsigned columns[kTightGroupMax]{};
    for (unsigned p = 0; p < count; ++p) columns[p] = weights[p].outputs;
    const auto grid = plan_bf16_verify_grid(columns, count, rows, compute_units, finer_buckets);
    const unsigned row_blocks = grid.rows_per_block == 0U ? 0U : (rows + grid.rows_per_block - 1U) / grid.rows_per_block;
    const auto& switches = dense_wide_switches();
    const auto schedule = core::rows::wide_dense_schedule(bf16_wide_shape(weights, count, rows, compute_units, row_blocks),
                                                          switches.sweep, switches.panel);
    using core::rows::WideSchedule;
    if (schedule == WideSchedule::resident || schedule == WideSchedule::streamed)
        return launch_bf16_resident_rows<RoundBf16>(weights, outputs, count, input, rows, stream,
                                                    schedule == WideSchedule::streamed);
    const bool panel = schedule == WideSchedule::panel_major;
    switch (grid.rows_per_block) {
    case 16U: return launch_bf16_tight_rows_group<16U, RoundBf16, true>(weights, outputs, count, input, rows, stream, panel);
    case 8U: return launch_bf16_tight_rows_group<8U, RoundBf16, true>(weights, outputs, count, input, rows, stream, panel);
    case 4U: return launch_bf16_tight_rows_group<4U, RoundBf16, true>(weights, outputs, count, input, rows, stream, panel);
    case 2U: return launch_bf16_tight_rows_group<2U, RoundBf16, true>(weights, outputs, count, input, rows, stream, panel);
    case 1U: return launch_bf16_tight_rows_group<1U, RoundBf16, true>(weights, outputs, count, input, rows, stream, panel);
    default: return hipErrorInvalidValue;
    }
}

// The caller validates the tight view and the live row count (1..16). Per-row bits do not depend on the bucket.
template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_tight_rows(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    if (rows <= 1U) launch_tight_rows<1, Format, RoundBf16>(w, input, output, rows, stream);
    else if (rows <= 2U) launch_tight_rows<2, Format, RoundBf16>(w, input, output, rows, stream);
    else if (rows <= 4U) launch_tight_rows<4, Format, RoundBf16>(w, input, output, rows, stream);
    else if (rows <= 8U) launch_tight_rows<8, Format, RoundBf16>(w, input, output, rows, stream);
    else launch_tight_rows<16, Format, RoundBf16>(w, input, output, rows, stream);
    return hipGetLastError();
}

template <bool RoundBf16 = false>
inline hipError_t enqueue_bf16_tight_rows(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    return enqueue_tight_rows<weight_decode::Format::bf16, RoundBf16>(w, input, output, rows, stream);
}

// Grouped launch of the same per-member sweep, including its row bucket and BF16 store.
template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_wide_tight_rows_group(WideTightGroup group, unsigned count, unsigned rows, hipStream_t stream) {
    if (count == 0U || count > kWideTightGroupMax || rows == 0U || rows > 16U) return hipErrorInvalidValue;
    unsigned outputs[kWideTightGroupMax]{};
    bool views_admitted = true;
    for (unsigned i = 0; i < count; ++i) {
        outputs[i] = group.w[i].outputs;
        views_admitted = views_admitted && view_streaming_admitted<Format>(group.w[i]);
    }
    const auto launch = [&]<unsigned Rows>() {
        constexpr unsigned tile = kTightTile<Rows, Format>;
        constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
        if (!plan_tight_blocks(outputs, count, 4U * tile, group.blocks)) return hipErrorInvalidValue;
        if constexpr (Rows <= 4U) {
            if (views_admitted && strix::core::mall_stream_weights_enabled()) {
                grouped_kernel<Rows, tile, Format, epilogue, WideTightGroup, true>
                    <<<group.blocks.total(), 128, 0, stream>>>(group, nullptr, rows);
                return hipGetLastError();
            }
        }
        grouped_kernel<Rows, tile, Format, epilogue, WideTightGroup, false>
            <<<group.blocks.total(), 128, 0, stream>>>(group, nullptr, rows);
        return hipGetLastError();
    };
    if (rows == 1U) return launch.template operator()<1U>();
    if (rows == 2U) return launch.template operator()<2U>();
    if (rows <= 4U) return launch.template operator()<4U>();
    if (rows <= 8U) return launch.template operator()<8U>();
    return launch.template operator()<16U>();
}

// The same wide group body used by a single window. The caller has admitted
// a TightGroupSweep and excluded other arithmetic (such as a decoded tile).
template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_tight_group_sweep(View w, const float* x, float* y, TightGroupSweep plan, hipStream_t stream) {
    if (!plan.eligible(kLongDecode<Format>, reinterpret_cast<std::uintptr_t>(x), reinterpret_cast<std::uintptr_t>(y)) ||
        w.inputs != plan.inputs || w.outputs != plan.count * plan.outputs || !w.data || !w.row_bytes)
        return hipErrorInvalidValue;
    WideTightGroup group{};
    for (unsigned g = 0; g < plan.count; ++g) {
        group.w[g] = w;
        group.w[g].data += std::size_t{g} * plan.outputs * w.row_bytes;
        group.w[g].outputs = plan.outputs;
    }
    for (unsigned first = 0U; first < plan.rows;) {
        const auto n = plan.chunk(first);
        for (unsigned g = 0; g < plan.count; ++g) {
            group.in[g] = x + plan.offset(g, first) * plan.inputs;
            group.out[g] = y + plan.offset(g, first) * plan.outputs;
        }
        const auto status = enqueue_wide_tight_rows_group<Format, RoundBf16>(group, plan.count, n, stream);
        if (status != hipSuccess) return status;
        first += n;
    }
    return hipSuccess;
}

// Same contract per view as enqueue_bf16_tight_rows; all views read the same input. One launch.
template <bool RoundBf16 = false>
inline hipError_t enqueue_bf16_tight_rows_group(const View* w, float* const* output, unsigned count,
                                                const float* input, unsigned rows, hipStream_t stream) {
    if (rows <= 1U) return launch_bf16_tight_rows_group<1, RoundBf16>(w, output, count, input, rows, stream);
    if (rows <= 2U) return launch_bf16_tight_rows_group<2, RoundBf16>(w, output, count, input, rows, stream);
    if (rows <= 4U) return launch_bf16_tight_rows_group<4, RoundBf16>(w, output, count, input, rows, stream);
    if (rows <= 8U) return launch_bf16_tight_rows_group<8, RoundBf16>(w, output, count, input, rows, stream);
    return launch_bf16_tight_rows_group<16, RoundBf16>(w, output, count, input, rows, stream);
}

// Any row count over a tight view (exact prefill windows), the bits of the 16-row loop
//   for (first = 0; first < rows; first += 16) enqueue_tight_rows(w, x + first row, y + first row, min(16, rest))
// in far fewer launches: every whole 16-row chunk runs in ONE grid (chunk_kernel, grid.y = chunk), the tail (< 16 rows)
// is one enqueue_tight_rows call. A 16-row launch of a narrow view has few column blocks (512 outputs: 32 blocks of 128
// threads on 40 CUs), so the loop is latency bound; the chunk grid fills the device with the same per-block work.
// Views wider than kChunkGridMaxBlocks column blocks keep the loop (use_chunk_grid).
// Rows of one view are independent (per-row bits do not depend on the bucket or the chunk), so the stored values are
// bitwise those of the loop (plan: tight_row_chunks above).

template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_tight_row_chunks(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    constexpr unsigned tile = kTightTile<kTightChunkRows, Format>, block_outputs = 4U * tile;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    if (rows == 0U) return hipSuccess;
    if (rows <= kTightChunkRows) return enqueue_tight_rows<Format, RoundBf16>(w, input, output, rows, stream);
    const auto plan = tight_row_chunks(rows);
    const unsigned blocks = (w.outputs + block_outputs - 1U) / block_outputs;
    if (!use_chunk_grid(blocks)) {  // a wide view: the incumbent 16-row loop
        for (unsigned first = 0; first < rows; first += kTightChunkRows) {
            const unsigned n = rows - first < kTightChunkRows ? rows - first : kTightChunkRows;
            if (const auto status = enqueue_tight_rows<Format, RoundBf16>(w, input + std::size_t{first} * w.inputs,
                                                                          output + std::size_t{first} * w.outputs, n, stream);
                status != hipSuccess)
                return status;
        }
        return hipSuccess;
    }
    for (unsigned c = 0; c < plan.chunks; c += kMaxGridY) {
        const unsigned n = plan.chunks - c < kMaxGridY ? plan.chunks - c : kMaxGridY;
        const std::size_t first = std::size_t{c} * kTightChunkRows;
        chunk_kernel<kTightChunkRows, tile, Format, epilogue>
            <<<dim3(blocks, n), 128, 0, stream>>>(w, input + first * w.inputs, output + first * w.outputs);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    if (plan.tail == 0U) return hipSuccess;
    const std::size_t first = std::size_t{plan.chunks} * kTightChunkRows;
    return enqueue_tight_rows<Format, RoundBf16>(w, input + first * w.inputs, output + first * w.outputs, plan.tail, stream);
}

} // namespace strix::core::dense_linear
#endif
