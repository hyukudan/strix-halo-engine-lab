#pragma once
// Dense decode projection binding of the shared small-row sweep (gemv_rows_direct.inc) to the shared
// BF16 / Q8_0 chunk decoders (weight_decode.hpp). out[r][o] = sum_k W[o][k] * x[r][k], rows 1..16.
// Epilogue kinds: store, or SiLU(gate) * up over two matrices that share every activation read.
// Home: shared (core): no model names; qwen35 binds it, Gemma4/Qwen4 can later.
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>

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

// Non-owning execution scratch view; its backend context owns the allocations.
struct DenseWideScratch {
    std::int8_t* codes = nullptr;
    float *deltas = nullptr, *g = nullptr, *u = nullptr;
};

// Host admission for embedding/dense inputs, shared by backend adapters.
inline std::uint32_t parse_u32(std::string_view text) {
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("expected an unsigned 32-bit decimal integer");
    return value;
}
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

#include "strix/decode_projection_group.hpp"

namespace strix::core::dense_linear {
// One launch for up to kTightGroupMax projections of one input (decode rows), indexed by the shared projection-group
// table (strix/decode_projection_group.hpp; the backend-neutral rows plan emits the same index per launch). Block b of
// the launch belongs to the projection p with first[p] <= b < first[p + 1] (decode::locate) and runs p's
// single-projection body as its block b - first[p], so every stored value is computed by the same instructions as in
// p's own launch (bitwise equal).
inline constexpr unsigned kTightGroupMax = 6U;  // 6 = the 3-column-role attention prepare (q, relative, sink, gate, k, v) of one layer
using TightBlocks = decode::GroupIndex<kTightGroupMax>;
inline constexpr unsigned kWideTightGroupMax = 8U;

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
} // namespace strix::core::dense_linear

#if defined(__HIPCC__)
#include "gemv_rows.hpp"
#include "strix/attn/group_indexer.hpp"
#include "weight_decode.hpp"

namespace strix::core::dense_linear {

enum class Epilogue : std::uint8_t { store, silu_mul, store_tight_rows, store_tight_rows_bf16, store_mapped, store_gathered,
                                     store_gathered_bf16 };

struct View {
    const std::uint8_t* data;
    unsigned inputs, outputs;
    std::size_t row_bytes;
};

__device__ __forceinline__ float wave_sum32(float v) {
    // Fixed butterfly (xor 16,8,4,2,1): identical bits for every schedule.
#pragma unroll
    for (unsigned m = 16U; m > 0U; m >>= 1U)
        v += __shfl_xor(v, int(m), 32);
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
                                    Format == weight_decode::Format::sp2_b32;
template <weight_decode::Format Format, unsigned Rows, unsigned Streams>
inline constexpr unsigned kRowGroup = kLongDecode<Format> && Rows > 4U ? 4U : Rows > 8U ? (Streams == 2U ? 4U : 8U) : Rows;

template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep>
__device__ __forceinline__ void body(View w, View up, const float* x, float* out, unsigned nrows, unsigned block,
                                     const std::uint32_t* ids = nullptr, const std::uint32_t* in_rows = nullptr,
                                     const std::uint32_t* out_rows = nullptr) {
    const unsigned first = (block * 4U + threadIdx.x / 32U) * T, lane = threadIdx.x % 32U;
    constexpr bool tight = Ep == Epilogue::store_tight_rows || Ep == Epilogue::store_tight_rows_bf16;
    constexpr bool gather = Ep == Epilogue::store_gathered || Ep == Epilogue::store_gathered_bf16;
    constexpr unsigned Streams = Ep == Epilogue::silu_mul ? 2U : 1U;
    const auto inputs = w.inputs, outputs = w.outputs;
#define GEMV_ROWS_WEIGHT_ROW(stream, o)                                                                              \
    (Ep == Epilogue::store_mapped ? w.data + std::size_t(ids ? ids[o] : (o)) * w.row_bytes                          \
     : (stream)                   ? up.data + std::size_t(o) * up.row_bytes                                         \
                                  : w.data + std::size_t(o) * w.row_bytes)
#define GEMV_ROWS_CHUNK weight_decode::Chunk<Format>
#define GEMV_ROWS_LOAD_CHUNK(row, start) weight_decode::Chunk<Format>(row, start)
#define GEMV_ROWS_LANE_SUM(partial) wave_sum32(partial)
#define GEMV_ROWS_ROW_GROUP (kRowGroup<Format, Rows, Streams>)
#define GEMV_ROWS_INPUT_ROW(row) (gather ? in_rows[(row)] : (tight && (row) != 0U && (row) >= nrows ? 0U : (row)))
#define GEMV_ROWS_STORE(row, o, sa, sb)                                                                              \
    if (lane == 0 && (o) < outputs && (row) < nrows)                                                               \
    out[std::size_t(gather ? out_rows[(row)] : (row)) * outputs + (o)] = (Ep == Epilogue::silu_mul ? silu(sa) * (sb) : \
        (Ep == Epilogue::store_tight_rows_bf16 || Ep == Epilogue::store_gathered_bf16) ? attn::group_indexer::bf16_round(sa) : (sa))
    if constexpr (Rows == 1U && T == 1U) {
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

// Tall form of `kernel` (enqueue_tight_row_chunks): block (x, y) runs the incumbent Rows-row body of column block x on
// the y-th whole Rows-row chunk of the launch. Each chunk is exactly one incumbent Rows-row call (same body, same
// nrows = Rows), only many of them share one grid.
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

template <weight_decode::Format Format>
__global__ void __launch_bounds__(128) mapped_rows_kernel(View w, const float* x, float* out, MappedRows m) {
    const unsigned count = *m.count;
    const bool all = count > m.capacity;
    if (!all) w.outputs = count;
    const unsigned blocks = (w.outputs + 3U) / 4U;
    for (unsigned block = blockIdx.x; block < blocks; block += gridDim.x)
        body<1U, 1U, Format, Epilogue::store_mapped>(w, w, x, out, 1U, block, all ? nullptr : m.ids);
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

template <unsigned Rows, unsigned T, weight_decode::Format Format, Epilogue Ep, class Group>
__global__ void __launch_bounds__(128) grouped_kernel(Group g, const float* x, unsigned nrows) {
    static_assert(Ep != Epilogue::silu_mul, "grouped projections store one matrix each");
    unsigned projection = 0U;
    std::uint32_t block = 0U;
    decode::locate(g.blocks.first, g.blocks.count, blockIdx.x, projection, block);
    if constexpr (requires { g.in; }) x = g.in[projection];
    body<Rows, T, Format, Ep>(g.w[projection], g.w[projection], x, g.out[projection], nrows, block);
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

template <weight_decode::Format Format, bool RoundBf16>
__global__ void __launch_bounds__(128) slot_rows_kernel(SlotRows g, const std::uint32_t* experts, const float* x) {
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    const unsigned slot = blockIdx.y, projection = blockIdx.z;
    const View w{g.table[projection][experts[slot]], g.inputs, g.outputs, g.row_bytes};
    body<1U, 1U, Format, epilogue>(w, w, x + std::size_t(slot / g.input_divisor) * g.inputs,
                                   g.out[projection] + std::size_t(slot) * g.outputs, 1U, blockIdx.x);
}

template <weight_decode::Format Format, bool RoundBf16 = false>
inline hipError_t enqueue_slot_rows(const SlotRows& g, unsigned projections, unsigned slots, const std::uint32_t* experts,
                                    const float* x, hipStream_t stream) {
    if (projections == 0U || projections > kSlotProjectionsMax || slots == 0U || g.input_divisor == 0U || g.outputs == 0U ||
        g.inputs % 16U != 0U)
        return hipErrorInvalidValue;
    slot_rows_kernel<Format, RoundBf16><<<dim3((g.outputs + 3U) / 4U, slots, projections), 128, 0, stream>>>(g, experts, x);
    return hipGetLastError();
}

// Outputs per wave. A decode row (Rows 1) runs one output per wave: twice the waves in flight, and every output keeps
// its own chunk / element order, so the bits match any other tile (cold BF16, T2 -> T1: K2304 x 3072 69 -> 63 us).
// The long decodes (kLongDecode) keep 2 outputs per wave at 16 rows: 4 x 16 accumulators plus the hoisted decodes spill.
template <unsigned Rows, weight_decode::Format Format = weight_decode::Format::bf16>
inline constexpr unsigned kTightTile = Rows == 1U ? 1U : Rows <= 8U || kLongDecode<Format> ? 2U : 4U;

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
        body<Rows, tile_outputs, Format, epilogue>(w, w, x, g.out[projection], count, block, nullptr, in_rows, out_rows);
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
    case 4U: expert_rows_kernel<4U, Format, RoundBf16><<<grid, 128, 0, stream>>>(g, x); break;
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
    kernel<Rows, tile, Format, epilogue>
        <<<(w.outputs + block_outputs - 1U) / block_outputs, 128, 0, stream>>>(w, w, input, output, rows);
}

template <unsigned Rows, bool RoundBf16 = false>
inline void launch_bf16_tight_rows(View w, const float* input, float* output, unsigned rows, hipStream_t stream) {
    launch_tight_rows<Rows, weight_decode::Format::bf16, RoundBf16>(w, input, output, rows, stream);
}

template <unsigned Rows, bool RoundBf16 = false>
inline hipError_t launch_bf16_tight_rows_group(const View* w, float* const* output, unsigned count,
                                               const float* input, unsigned rows, hipStream_t stream) {
    constexpr unsigned tile = kTightTile<Rows>;
    constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
    if (count == 0U || count > kTightGroupMax) return hipErrorInvalidValue;
    TightGroup group{};
    unsigned outputs[kTightGroupMax]{};
    for (unsigned p = 0; p < count; ++p) {
        group.w[p] = w[p];
        group.out[p] = output[p];
        outputs[p] = w[p].outputs;
    }
    if (!plan_tight_blocks(outputs, count, 4U * tile, group.blocks)) return hipErrorInvalidValue;
    grouped_kernel<Rows, tile, weight_decode::Format::bf16, epilogue, TightGroup>
        <<<group.blocks.first[count], 128, 0, stream>>>(group, input, rows);
    return hipGetLastError();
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
    for (unsigned i = 0; i < count; ++i) outputs[i] = group.w[i].outputs;
    const auto launch = [&]<unsigned Rows>() {
        constexpr unsigned tile = kTightTile<Rows, Format>;
        constexpr auto epilogue = RoundBf16 ? Epilogue::store_tight_rows_bf16 : Epilogue::store_tight_rows;
        if (!plan_tight_blocks(outputs, count, 4U * tile, group.blocks)) return hipErrorInvalidValue;
        grouped_kernel<Rows, tile, Format, epilogue, WideTightGroup>
            <<<group.blocks.total(), 128, 0, stream>>>(group, nullptr, rows);
        return hipGetLastError();
    };
    if (rows == 1U) return launch.template operator()<1U>();
    if (rows == 2U) return launch.template operator()<2U>();
    if (rows <= 4U) return launch.template operator()<4U>();
    if (rows <= 8U) return launch.template operator()<8U>();
    return launch.template operator()<16U>();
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
