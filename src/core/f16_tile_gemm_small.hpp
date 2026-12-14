#pragma once

// Small-M schedule of the f16 tile GEMM family for low-bit resident rows (q4_g64 / q6_g64, strix/weight/host_lowbit.hpp):
// 16 or 32 rows per row block, FP16 WMMA for the row products (the cost per weight does not grow with the rows the way
// the VALU rows sweep's does); the row blocks of one panel re-read its bytes from the cache, not from DRAM.
//
// Class: FAST (FP16 activations). Arithmetic: the one of the 128-row projection tile with the low-bit staging trait
// (f16_tile_gemm.hpp gemm_lowbit_projections, core/lowbit_f16_staging.hpp), bit for bit:
//   y[r][n] = sum over K64 groups g in ascending order, from +0, of  fma(S_g, float(d[n][g]), y),
//   S_g = WMMA chain from +0 over the four K16 units of g in ascending k of  fp16(a[r][k]) x code[n][k],
// codes as exact FP16 integers (lowbit_f16::integer_pairs), A packed by detail::pack. There is no K split, so a row's
// bits depend only on its activation row, the weights and K: not on the row count, the row tile, the projection
// grouping, or which of the two routes (core/resident_row_plan.hpp) runs the launch.
//
// CTA: one 64-column projection panel (the panel of the projection tile), 4 waves x 16 columns, 128 threads. A stage is
// one superblock (K128): all threads stage A (FP32 -> FP16) into LDS once per stage. A lane holds ONE column (lane % 16;
// lanes 16..31 replicate it, as the WMMA operand layout requires): it loads that column's superblock (q4 64 B codes, q6
// + 32 B 2-bit plane, the scale word) kPrefetch stages ahead, so its accumulator elements share one scale per group.
//
// The K loop (run) is the shared code-as-operand trait of the family: an Operand trait supplies the column's superblock
// as exact FP16 WMMA operands and one FP32 multiplier per group (LowBitOperand here; NVFP4 / MXFP8 in
// core/microscaled_f16_staging.hpp), a Tile binding supplies rows, weights, A chunks and the store (ProjectionTile here;
// the grouped expert tiles in moe_core/grouped_microscaled.hpp). Every operand and binding runs this one schedule.

#include "core/f16_tile_gemm.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/lowbit_f16_staging.hpp"
#include "strix/core/sp4_split_k_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <optional>
#include <type_traits>

#if defined(__HIPCC__)
namespace strix::core::f16_tile_gemm::small_m {

// Row tiles of a row block: 1 or 2 for projections whose panel re-reads hit the cache (three tiles per CTA measured
// slower than three one-tile row blocks); 4 for the SP4 head, whose panels stream from DRAM once per row block.
inline constexpr unsigned kWaveColumns = 16U, kMaxRowTiles = 4U, kGroups = 2U, kPrefetch = 2U;

template <unsigned RowTiles>
struct Schedule {
    static_assert(RowTiles >= 1U && RowTiles <= kMaxRowTiles);
    static constexpr unsigned kRows = 16U * RowTiles, kThreads = 128U, kStageK = 64U * kGroups;
    static constexpr unsigned kChunksPerRow = kStageK / 8U, kAChunks = kRows * kChunksPerRow / kThreads;
    static constexpr unsigned kPitch = kStageK / 2U + 4U;  // dwords per LDS row: data + 4 pad (b128 reads conflict free)
    static_assert(kRows * kChunksPerRow % kThreads == 0U);
    struct alignas(16) Storage {
        std::uint32_t a[kRows][kPitch];
    };
    struct alignas(16) SingleRowStorage {
        std::uint32_t a[1][kStageK / 2U];
    };
};

// Superblock `index` of one column (two groups).
template <class Storage>
struct BlockWords {
    lowbit_f16::Words4 c[2U * kGroups];  // 4-bit plane, 32 bytes per group, element j in nibble j of the byte stream
    lowbit_f16::Words4 h[Storage::high_bytes != 0U ? kGroups : 1U];  // q6 2-bit plane, 16 bytes per group
    std::uint32_t scale;  // FP16 scale of group gi in bits 16 gi .. 16 gi + 15
};

template <class Storage>
__device__ __forceinline__ BlockWords<Storage> load_block(const std::uint8_t* row, unsigned index) {
    const auto* block = row + std::size_t{index} * Storage::bytes;
    BlockWords<Storage> w{};
#pragma unroll
    for (unsigned i = 0; i < 2U * kGroups; ++i) w.c[i] = *(lowbit_f16::Words4G*)(block + 16U * i);
    if constexpr (Storage::high_bytes != 0U)
#pragma unroll
        for (unsigned i = 0; i < kGroups; ++i) w.h[i] = *(lowbit_f16::Words4G*)(block + Storage::low_bytes + 16U * i);
    w.scale = *(lowbit_f16::WordsG*)(block + Storage::scale_offset);
    return w;
}

// Operand trait of the q4_g64 / q6_g64 resident rows: Words = one superblock (two groups) of one column, unit u of group
// gi = the exact FP16 integer codes of elements 64 gi + 16 u .. + 16 of the block, scale = the group's FP16 scale.
// ScalePolicy::folded (FAST / TURBO candidate, core/lowbit_f16_staging.hpp): unit = fp16(code x d) pairs and kFolded,
// so run() chains every unit into the accumulator (the tile's folded staging arithmetic, bit for bit).
template <class Storage, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
struct LowBitOperand {
    static constexpr bool kFolded = Policy == lowbit_f16::ScalePolicy::folded;
    static constexpr unsigned kGroup = Storage::group, kUnits = Storage::group / 16U, kSuperK = Storage::elements;
    static_assert(kGroup == 64U && kSuperK == 64U * kGroups);
    using Row = const std::uint8_t*;
    using Words = BlockWords<Storage>;
    __device__ __forceinline__ static Words load(Row row, unsigned index) { return load_block<Storage>(row, index); }
    __device__ __forceinline__ static void unit(const Words& w, unsigned gi, unsigned u, std::uint32_t (&words)[8]) {
        // Unit u of group gi: code words 8 gi + 2 u and + 1 (8 elements each), 2-bit plane word 4 gi + u.
        const unsigned word = 8U * gi + 2U * u;
        std::uint32_t hi = 0U;
        if constexpr (Storage::high_bytes != 0U) hi = w.h[gi][u];
        if constexpr (kFolded)
            lowbit_f16::folded_pairs<Storage>(w.c[word / 4U][word % 4U], w.c[word / 4U][word % 4U + 1U], hi,
                                              w.scale >> (16U * gi), words);
        else lowbit_f16::integer_pairs<Storage>(w.c[word / 4U][word % 4U], w.c[word / 4U][word % 4U + 1U], hi, words);
    }
    __device__ __forceinline__ static float scale(const Words& w, unsigned gi) {
        return lowbit_f16::scale_value(w.scale >> (16U * gi));
    }
};

// Operand trait of the Strix pack SP4 rows with the fixed table (weight::kSP4TWeightStorage, strix/weight/host_lowbit.hpp
// sp::SP4Storage: 64 code bytes then 4 scale bytes per 128 elements). Unit u of group gi (K32) = the exact FP16 values
// +-table[index] of elements 32 gi + 16 u .. + 16; scale = the scale byte b = e << 3 | m as (1 + m / 8) 2^e, exact in
// FP32. The tensor's 2^base is the binding's (Sp4ProjectionTile::store), as NVFP4's outer scale: a power of two, so
// moving the factor requires that the intermediate exponent range be preserved as well.
struct Sp4Operand {
    using Storage = weight::sp::SP4Storage;
    static constexpr unsigned kGroup = Storage::group, kUnits = kGroup / 16U, kSuperK = Storage::elements;
    static_assert(kGroup == 32U && kSuperK == 64U * kGroups && Storage::scale_offset == 64U);
    static constexpr lowbit_f16::SignIndexTable kTable = lowbit_f16::sign_index_table(weight::sp::default_table<4>());
    using Row = const std::uint8_t*;
    struct Words {
        lowbit_f16::Words4 c[4];  // 64 code bytes, element j in nibble j of the byte stream
        std::uint32_t scale;      // scale byte of group gi in bits 8 gi .. 8 gi + 7
    };
    __device__ __forceinline__ static Words load(Row row, unsigned index) {
        const auto* block = row + std::size_t{index} * Storage::bytes;
        Words w{};
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) w.c[i] = *(lowbit_f16::Words4G*)(block + 16U * i);
        w.scale = *(lowbit_f16::WordsG*)(block + Storage::scale_offset);
        return w;
    }
    __device__ __forceinline__ static void unit(const Words& w, unsigned gi, unsigned u, std::uint32_t (&words)[8]) {
        const unsigned word = 4U * gi + 2U * u;  // 8 elements per code word
        lowbit_f16::sign_index_pairs<kTable>(w.c[word / 4U][word % 4U], words);
        lowbit_f16::sign_index_pairs<kTable>(w.c[word / 4U][word % 4U + 1U], words + 4);
    }
    __device__ __forceinline__ static float scale(const Words& w, unsigned gi) {
        return __builtin_bit_cast(float, weight::sp::scale_bits(static_cast<std::uint8_t>(w.scale >> (8U * gi)), 0));
    }
};

// The K loop of the small-M schedule over one bound tile. Operand: the weight trait (LowBitOperand, or
// core/microscaled_f16_staging.hpp): kGroup elements per scale group (a multiple of 16, dividing 64), kUnits = kGroup / 16
// WMMA units per group, kSuperK = 128 elements per superblock (one stage), Words = the superblock of a column, load(row,
// index), unit() = FP16 pairs of 16 of its elements, scale() = the group's FP32 multiplier (an Operand with kFolded true
// has the scale inside unit() and every unit chains into the accumulator). Tile (a binding): K (% 128 ==
// 0), rows (live rows of the tile), columns() (output columns), row(column) (the column's weight row), AChunk / load_a(row, k, kl, in) /
// pack_a (8 A elements of row `row` from k + kl, zero when !in, as 4 FP16 pair words) and store(row, column, sum); an optional
// before_store() runs on every thread before the stores. The CTA covers rows 16 RowTiles row_block .. + 16 RowTiles.
template <class Operand> inline constexpr bool folded_operand = requires { requires Operand::kFolded; };

// When a lane refills its weight ring slot (speed only: every product, sum and store is the same, in the same order).
//   incumbent: right after reading the slot, before the stage's WMMAs, and only while a stage is left. The compiler
//              keeps the read slot alive across the WMMAs in other registers and joins the skipped / loaded slot with
//              register copies, so it waits for every load in flight (s_waitcnt vmcnt(0)) at the end of each stage:
//              a weight load overlaps one stage's WMMAs only (gfx1151 ISA of sp4_kernel<1, 10, true>).
//   after_mma: after the stage's WMMAs, into the slot just consumed, unconditionally (the last stages re-read the final
//              stage's valid bytes, unused): no copy, so the next stage's barrier waits for the A chunk only and kDepth
//              stages of weights stay in flight across the barriers. Pays where the grid has few waves per CU (narrow
//              projections at one row: the latency of each wave's loads is the time of the launch).
enum class Refill { incumbent, after_mma };

// Optional tile hooks: stage(column) runs on every thread before the K loop (a store tail's operands load under the
// weight stream) and store(staged, row, column, sum) receives them; a tile without stage() keeps store(row, column, sum).
struct NoStaged {};
template <class Tile>
__device__ __forceinline__ auto stage_tile(const Tile& tile, unsigned column) {
    if constexpr (requires { tile.stage(column); }) return tile.stage(column);
    else return NoStaged{};
}
template <class Tile, class Staged>
__device__ __forceinline__ void store_tile(const Tile& tile, const Staged& staged, unsigned row, unsigned column,
                                           float sum) {
    if constexpr (requires { tile.store(staged, row, column, sum); }) tile.store(staged, row, column, sum);
    else tile.store(row, column, sum);
}

template <class Operand, unsigned RowTiles, bool LiveRowsOnly = false, bool SingleRow = false,
          Refill RefillPolicy = Refill::incumbent, class Tile>
__device__ __forceinline__ void run(const Tile& tile, unsigned row_block, unsigned col0) {
    constexpr unsigned kDepth = kPrefetch, kStageGroups = 64U * kGroups / Operand::kGroup;
    using Sched = Schedule<RowTiles>;
    using Words = typename Operand::Words;
    static_assert(Operand::kSuperK == Sched::kStageK);
    static_assert(!SingleRow || (RowTiles == 1U && !LiveRowsOnly));
    constexpr unsigned kBuffers = 1U;
    constexpr unsigned kARows = Sched::kRows;
    constexpr unsigned kAChunks = SingleRow ? 1U : Sched::kAChunks;
    constexpr unsigned kSums = SingleRow ? 1U : 8U;
    static_assert(kDepth % kBuffers == 0U && kARows * Sched::kChunksPerRow % Sched::kThreads == 0U);
    using Storage = std::conditional_t<SingleRow, typename Sched::SingleRowStorage, typename Sched::Storage>;
    __shared__ Storage lds[kBuffers];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wn = tid >> 5U;
    const unsigned c = lane & 15U;
    const unsigned K = tile.K, rows = tile.rows;
    const unsigned col = col0 + kWaveColumns * wn + c;
    const bool live = col < tile.columns();
    // Columns past the outputs read the panel's first column (valid bytes) and never store.
    const typename Operand::Row wrow = tile.row(live ? col : col0);
    [[maybe_unused]] const auto staged = stage_tile(tile, live ? col : col0);
    const unsigned r0 = row_block * Sched::kRows;
    const unsigned live_rows = rows - r0 >= Sched::kRows ? Sched::kRows : rows - r0;
    // A launched row block has >= 1 live row, so one row tile is always live (compile-time: no per-WMMA branch).
    const unsigned live_tiles = RowTiles == 1U ? 1U : (live_rows + 15U) / 16U;
    const unsigned stages = K / Sched::kStageK;  // block t = stage t (K % 128 == 0)

    // A stager: 8-element chunk q = tid + kThreads j of stage t = row q / kChunksPerRow, k kStageK t + 8 (q % kChunksPerRow).
    // Rows past `rows` stage zeros.
    typename Tile::AChunk ra[kAChunks];
    const auto load_a = [&](unsigned t) __attribute__((always_inline)) {
        if constexpr (SingleRow) {
            ra[0] = tile.load_a(0U, Sched::kStageK * t, 8U * c, lane < 16U);
        } else {
#pragma unroll
            for (unsigned j = 0; j < kAChunks; ++j) {
                const unsigned q = tid + Sched::kThreads * j, row = q / Sched::kChunksPerRow;
                ra[j] = tile.load_a(r0 + row, Sched::kStageK * t, 8U * (q % Sched::kChunksPerRow), row < live_rows);
            }
        }
    };
    const auto publish_a = [&](Storage& stage) __attribute__((always_inline)) {
        if constexpr (SingleRow) {
            if (lane < 16U) *reinterpret_cast<U4*>(&stage.a[0][4U * c]) = Tile::pack_a(ra[0]);
        } else {
#pragma unroll
            for (unsigned j = 0; j < kAChunks; ++j) {
                const unsigned q = tid + Sched::kThreads * j, row = q / Sched::kChunksPerRow;
                if constexpr (LiveRowsOnly)
                    if (row >= live_rows) continue;
                const unsigned dword = 4U * (q % Sched::kChunksPerRow);
                if constexpr (requires { tile.pack_a(ra[j], row); })
                    *reinterpret_cast<U4*>(&stage.a[row][dword]) = tile.pack_a(ra[j], row);
                else
                    *reinterpret_cast<U4*>(&stage.a[row][dword]) = Tile::pack_a(ra[j]);
            }
        }
    };

    const auto fragment_a = [&](const Storage& stage, unsigned m, unsigned unit) __attribute__((always_inline)) {
        // The singleton wave broadcasts row zero.
        const unsigned row = SingleRow ? 0U : 16U * m + c;
        return detail::fragment(&stage.a[row][8U * unit]);
    };
    const auto sync_a = []() __attribute__((always_inline)) {
        if constexpr (SingleRow) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        } else {
            __syncthreads();
        }
    };

    // LiveRowsOnly: the padding rows have no LDS writer; zero them once, so every stage's WMMAs read zero A rows there
    // (no per-unit fragment select; a padding row's output is never stored and a live row's bits do not depend on it).
    if constexpr (LiveRowsOnly) {
#pragma unroll
        for (unsigned bank = 0U; bank < kBuffers; ++bank)
            for (unsigned i = tid; i < (kARows - live_rows) * Sched::kPitch; i += Sched::kThreads)
                lds[bank].a[live_rows + i / Sched::kPitch][i % Sched::kPitch] = 0U;
    }
    Words ring[kDepth];
#pragma unroll
    for (unsigned p = 0; p < kDepth; ++p) ring[p] = p < stages ? Operand::load(wrow, p) : Words{};
    load_a(0U);
    Float8 acc[RowTiles] = {};
    for (unsigned t0 = 0; t0 < stages; t0 += kDepth) {
#pragma unroll
        for (unsigned p = 0; p < kDepth; ++p) {
            const unsigned t = t0 + p;
            if (t >= stages) break;  // uniform
            auto& stage = lds[p % kBuffers];
            sync_a();
            publish_a(stage);
            sync_a();
            if (t + 1U < stages) load_a(t + 1U);  // in flight across this stage's WMMAs
            const Words w = ring[p];
            if constexpr (RefillPolicy == Refill::incumbent) {
                if (t + kDepth < stages) ring[p] = Operand::load(wrow, t + kDepth);
            }
            const auto refill = [&]() __attribute__((always_inline)) {
                if constexpr (RefillPolicy == Refill::after_mma)
                    ring[p] = Operand::load(wrow, t + kDepth < stages ? t + kDepth : stages - 1U);
            };
            if constexpr (folded_operand<Operand>) {
#pragma unroll
                for (unsigned v = 0; v < kStageGroups * Operand::kUnits; ++v) {
                    std::uint32_t words[8];
                    Operand::unit(w, v / Operand::kUnits, v % Operand::kUnits, words);
                    const Frag fb{words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]};
#pragma unroll
                    for (unsigned m = 0; m < RowTiles; ++m)
                        if (m < live_tiles) acc[m] = detail::LowBitMma{}(fragment_a(stage, m, v), fb, acc[m]);
                }
                refill();
                continue;
            }
#pragma unroll
            for (unsigned gi = 0; gi < kStageGroups; ++gi) {
                detail::LowBitGroup sum[RowTiles] = {};
#pragma unroll
                for (unsigned u = 0; u < Operand::kUnits; ++u) {
                    std::uint32_t words[8];
                    Operand::unit(w, gi, u, words);
                    const Frag fb{words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]};
#pragma unroll
                    for (unsigned m = 0; m < RowTiles; ++m)
                        if (m < live_tiles)
                            sum[m].add(fragment_a(stage, m, Operand::kUnits * gi + u), fb);
                }
                const auto d = Operand::scale(w, gi);
#pragma unroll
                for (unsigned m = 0; m < RowTiles; ++m)
                    if (m < live_tiles) sum[m].template apply<kSums>(d, acc[m]);
            }
            refill();
        }
    }
    if constexpr (requires { tile.before_store(); }) tile.before_store();
    if constexpr (SingleRow) {
        if (live && lane < 16U) store_tile(tile, staged, 0U, col, acc[0][0]);
    } else {
        if (!live) return;
        // acc[m][j] -> row r0 + 16 m + 2 j + lane / 16, column col.
#pragma unroll
        for (unsigned m = 0; m < RowTiles; ++m)
            if (m < live_tiles)
#pragma unroll
                for (unsigned j = 0; j < kSums; ++j) {
                    const unsigned r = 16U * m + 2U * j + (lane >> 4U);
                    if (r < live_rows) store_tile(tile, staged, r0 + r, col, acc[m][j]);
                }
    }
}

// Binding of a projection group (dense rows, FP32 activations [rows][K] staged as FP16): panel blockIdx.x of the group,
// row block blockIdx.y.
struct ProjectionTile {
    struct AChunk {
        Float4 v[2];
    };
    const float* a;
    unsigned rows, K;
    std::size_t w_row_bytes;
    const Q8WeightProjection* projection;

    __device__ __forceinline__ unsigned columns() const { return projection->outputs; }
    __device__ __forceinline__ const std::uint8_t* row(unsigned column) const {
        return projection->weights + std::size_t{column} * w_row_bytes;
    }
    __device__ __forceinline__ AChunk load_a(unsigned row, unsigned k, unsigned kl, bool in) const {
        const float* src = a + std::size_t{row} * K + k + kl;
        AChunk chunk;
        chunk.v[0] = in ? *reinterpret_cast<const Float4*>(src) : Float4{};
        chunk.v[1] = in ? *reinterpret_cast<const Float4*>(src + 4) : Float4{};
        return chunk;
    }
    __device__ __forceinline__ static U4 pack_a(const AChunk& x) {
        return U4{detail::pack(x.v[0][0], x.v[0][1]), detail::pack(x.v[0][2], x.v[0][3]),
                  detail::pack(x.v[1][0], x.v[1][1]), detail::pack(x.v[1][2], x.v[1][3])};
    }
    __device__ __forceinline__ void store(unsigned r, unsigned column, float sum) const {
        projection->output[std::size_t{r} * projection->outputs + column] = sum;
    }
};

// The projection binding with one outer FP32 factor per projection (a power of two: the Strix pack tensor base).
template <unsigned Capacity>
struct OuterScales {
    float value[Capacity];
};
// Activation rows of a group member. SharedInput: every member reads `a` (the incumbent launches). MemberInputs:
// member i reads its own rows (rows x K floats at a[i]), so projections of different inputs share one launch. A CTA
// covers one panel of one member, so the per-column K chain, and therefore every output bit, is the standalone one.
struct SharedInput {
    __device__ __forceinline__ const float* operator()(const float* a, unsigned) const { return a; }
};
template <unsigned Capacity>
struct MemberInputs {
    const float* a[Capacity];
    __device__ __forceinline__ const float* operator()(const float*, unsigned index) const { return a[index]; }
};
struct Sp4ProjectionTile : ProjectionTile {
    float outer;
    __device__ __forceinline__ void store(unsigned r, unsigned column, float sum) const {
        ProjectionTile::store(r, column, sum * outer);
    }
};

template <unsigned RowTiles, unsigned Capacity, bool LiveRowsOnly = false, class Inputs = SharedInput,
          Refill RefillPolicy = Refill::incumbent>
__global__ __launch_bounds__(128)  // Schedule::kThreads
void sp4_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes, Q8WeightProjectionGroup<Capacity> group,
                OuterScales<Capacity> outer, Inputs inputs = {}) {
    const unsigned panel = blockIdx.x;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned col0 = (panel - group.first_panel[index]) * kProjectionPanel;
    const Sp4ProjectionTile tile{{inputs(a, index), rows, K, w_row_bytes, &projection}, outer.value[index]};
    run<Sp4Operand, RowTiles, LiveRowsOnly, false, RefillPolicy>(tile, blockIdx.y, col0);
}

inline constexpr unsigned kSp4WavesPerPanel = kProjectionPanel / kWaveColumns;
static_assert(kProjectionPanel % kWaveColumns == 0U);

template <unsigned Capacity, class Inputs = SharedInput, Refill RefillPolicy = Refill::incumbent>
__global__ __launch_bounds__(32)
void sp4_single_wave_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes,
                            Q8WeightProjectionGroup<Capacity> group, OuterScales<Capacity> outer, Inputs inputs = {}) {
    const unsigned panel = blockIdx.x / kSp4WavesPerPanel;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned col0 = (panel - group.first_panel[index]) * kProjectionPanel +
                          blockIdx.x % kSp4WavesPerPanel * kWaveColumns;
    if (col0 >= projection.outputs) return;
    const Sp4ProjectionTile tile{{inputs(a, index), rows, K, w_row_bytes, &projection}, outer.value[index]};
    run<Sp4Operand, 1U, false, true, RefillPolicy>(tile, 0U, col0);
}

// One decode row of ONE SP4 projection followed by the separate Bf16Round of its output and a per-channel store tail
// (the moe_core::r1_tail stage / finish contract, e.g. ConvResidualTail), as one launch: the K chain of sp4_kernel<1,
// 1, true> (same sum, same 2^base product), then the stored value v = weight::scalar_float::bf16_round(sum x 2^base)
// (the bits of the row_transforms::Bf16Round pass over the stored sum, NaN payloads included) and tail.finish(staged,
// 0, column, v). Each lane stages its column's tail operands before the K loop. A tail with a whole-launch consumer
// (residual_mix::ReadoutTail: block_epilogue, kBlockThreads == 128) runs it after every store of the block.
template <class Tail>
struct Sp4RoundTailTile : Sp4ProjectionTile {
    const Tail* tail;
    __device__ __forceinline__ auto stage(unsigned column) const { return tail->stage(0U, column); }
    template <class Staged>
    __device__ __forceinline__ void store(const Staged& staged, unsigned r, unsigned column, float sum) const {
        const float stored = weight::scalar_float::bf16_round(sum * outer);
        ProjectionTile::store(r, column, stored);
        tail->finish(staged, 0U, column, stored);
    }
};

template <class Tail, Refill RefillPolicy>
__global__ __launch_bounds__(128)  // Schedule::kThreads
void sp4_round_tail_kernel(const float* a, unsigned K, std::size_t w_row_bytes, Q8WeightProjection projection, float outer,
                           Tail tail) {
    const Sp4RoundTailTile<Tail> tile{{{a, 1U, K, w_row_bytes, &projection}, outer}, &tail};
    run<Sp4Operand, 1U, true, false, RefillPolicy>(tile, 0U, blockIdx.x * kProjectionPanel);
    if constexpr (requires { tail.block_epilogue(); }) {
        static_assert(Tail::kBlockThreads == Schedule<1U>::kThreads);
        tail.block_epilogue();
    }
}

// Reuse the SP4 K loop with a stage-aligned subrange of the full activation and packed weight rows.
// Partial planes are [slice][row][panel][column in panel], so a projection's padded tail is never read.
struct Sp4SplitProjectionTile {
    using AChunk = ProjectionTile::AChunk;

    ProjectionTile full;
    unsigned rows, K, first_stage;
    std::size_t pitch;
    float* partial;

    __device__ __forceinline__ unsigned columns() const { return full.columns(); }
    __device__ __forceinline__ const std::uint8_t* row(unsigned column) const {
        return full.row(column) + std::size_t{first_stage} * Sp4Operand::Storage::bytes;
    }
    __device__ __forceinline__ AChunk load_a(unsigned row, unsigned k, unsigned kl, bool in) const {
        return full.load_a(row, first_stage * kSp4SplitKStage + k, kl, in);
    }
    __device__ __forceinline__ static U4 pack_a(const AChunk& x) { return ProjectionTile::pack_a(x); }
    __device__ __forceinline__ void store(unsigned r, unsigned column, float sum) const {
        partial[std::size_t{r} * pitch + column] = sum;
    }
};

template <unsigned Capacity, bool LiveRowsOnly, unsigned Slices, class Inputs = SharedInput>
__global__ __launch_bounds__(128)
void sp4_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes,
                Q8WeightProjectionGroup<Capacity> group, float* partials, Inputs inputs = {}) {
    static_assert(Slices == 2U || Slices == 4U);
    static_assert(kProjectionPanel == kSp4SplitKPanel && Sp4Operand::kSuperK == kSp4SplitKStage &&
                  Schedule<1U>::kRows == kSp4SplitKMaxRows);
    const unsigned panel = blockIdx.x, slice = blockIdx.z;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned col0 = (panel - group.first_panel[index]) * kProjectionPanel;
    const auto stages = ::strix::core::rows::split_range(K / kSp4SplitKStage, Slices, slice);
    const auto pitch = std::size_t{group.first_panel[group.count]} * kProjectionPanel;
    auto* partial = partials + std::size_t{slice} * rows * pitch + std::size_t{group.first_panel[index]} * kProjectionPanel;
    const Sp4SplitProjectionTile tile{{inputs(a, index), rows, K, w_row_bytes, &projection}, rows,
                                      (stages.end - stages.begin) * kSp4SplitKStage, stages.begin, pitch, partial};
    run<Sp4Operand, 1U, LiveRowsOnly>(tile, 0U, col0);
}

template <unsigned Capacity, unsigned Slices>
__global__ __launch_bounds__(kSp4SplitKPanel)
void sp4_reduce_kernel(unsigned rows, Q8WeightProjectionGroup<Capacity> group, OuterScales<Capacity> outer,
                       const float* partials) {
    const unsigned panel = blockIdx.x, r = blockIdx.y;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned column = (panel - group.first_panel[index]) * kProjectionPanel + threadIdx.x;
    if (column >= projection.outputs) return;
    const auto pitch = std::size_t{group.first_panel[group.count]} * kProjectionPanel;
    const auto at = std::size_t{r} * pitch + std::size_t{panel} * kProjectionPanel + threadIdx.x;
    projection.output[std::size_t{r} * projection.outputs + column] =
        reduce_sp4_split_k<Slices>(partials + at, rows * pitch, outer.value[index]);
}

template <class Storage, unsigned RowTiles, unsigned Capacity, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
__global__ __launch_bounds__(128)  // Schedule::kThreads
void lowbit_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes, Q8WeightProjectionGroup<Capacity> group) {
    const unsigned panel = blockIdx.x;
    unsigned index = 0U;
    while (index + 1U < group.count && panel >= group.first_panel[index + 1U]) ++index;
    const auto& projection = group.projections[index];
    const unsigned col0 = (panel - group.first_panel[index]) * kProjectionPanel;
    const ProjectionTile tile{a, rows, K, w_row_bytes, &projection};
    run<LowBitOperand<Storage, Policy>, RowTiles>(tile, blockIdx.y, col0);
}

template <class Storage, unsigned RowTiles, unsigned Capacity, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
inline void launch(const float* a, unsigned rows, unsigned K, const Q8WeightProjectionGroup<Capacity>& group, hipStream_t stream) {
    const dim3 grid(group.first_panel[group.count], (rows + 16U * RowTiles - 1U) / (16U * RowTiles));
    const auto w_row_bytes = static_cast<std::size_t>(Storage::row_bytes(K));
    STRIX_HIP_LAUNCH(Rdna3Layout, lowbit_kernel<Storage, RowTiles, Capacity, Policy><<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group));
}

// rows >= 1, K % 128 == 0: 16-row blocks, or one 32-row block per 32 rows when `wide_block` (the caller's device plan,
// core/resident_row_plan.hpp lowbit_wide_block; speed only: both blocks give the same bits per row).
template <class Storage, unsigned Capacity, lowbit_f16::ScalePolicy Policy = lowbit_f16::ScalePolicy::group>
inline hipError_t gemm_lowbit(const float* a, unsigned rows, unsigned K, const Q8WeightProjectionGroup<Capacity>& group,
                              hipStream_t stream, bool wide_block = false) {
    static_assert(Capacity <= 32U);
    if (wide_block) launch<Storage, 2U, Capacity, Policy>(a, rows, K, group, stream);
    else launch<Storage, 1U, Capacity, Policy>(a, rows, K, group, stream);
    return hipGetLastError();
}

// SP4 rows (weight::kSP4TWeightStorage), the small-M schedule at every row count (rows >= 1, rows <= 65535 x 16 x the
// row tiles, K % 128 == 0). The partial tile zeroes the padding rows' LDS once and skips their per-stage stores.
// Set STRIX_SP4_LIVE_ROWS=0 before startup to use the full-tile staging schedule for those rows.
inline bool sp4_stage_live_rows(unsigned rows) {
    static const bool enabled = envcfg::flag("STRIX_SP4_LIVE_ROWS", true);
    return enabled && rows < 16U;
}

inline bool sp4_single_wave(unsigned rows, unsigned panels) {
    static const bool enabled = envcfg::flag("STRIX_HIP_SP4_SINGLE_WAVE", false);
    if (!enabled || rows != 1U || !sp4_stage_live_rows(rows)) return false;
    namespace arch = ::strix::hip::arch;
    const auto& device = arch::detail::current_device_caps();
    const auto units = device.processors.compute_units;
    // Narrow grids have few independent workgroups. Keep the four-wave schedule on wide projections.
    return arch::target_from_name(device.arch) == arch::Target::Gfx1151 && panels != 0U &&
           std::uint64_t{panels} <= 2U * std::uint64_t{units};
}

// The weight refill of the partial-tile (rows < 16) and single-wave launches (Refill above; same bits either way).
// STRIX_HIP_SP4_REFILL_AFTER=1 before startup selects Refill::after_mma (bound by the turbo-wide plain preset);
// unset or 0 keeps the incumbent schedule and its machine code.
inline bool sp4_refill_after() {
    static const bool enabled = envcfg::flag("STRIX_HIP_SP4_REFILL_AFTER", false);
    return enabled;
}

// row_tiles (1, 2 or 4) sets the 16-row tiles of a CTA past the live-rows schedule; every tile runs its row's one-row
// K chain on the shared weight fragment, so the bits do not depend on it.
template <unsigned Capacity, class Inputs = SharedInput>
inline hipError_t gemm_sp4_tiles(const float* a, unsigned rows, unsigned K, const Q8WeightProjectionGroup<Capacity>& group,
                                 const OuterScales<Capacity>& outer, hipStream_t stream, unsigned row_tiles,
                                 Inputs inputs = {}) {
    static_assert(Capacity <= 32U);
    if (row_tiles != 1U && row_tiles != 2U && row_tiles != 4U) return hipErrorInvalidValue;
    const auto w_row_bytes = static_cast<std::size_t>(weight::sp::SP4Storage::row_bytes(K));
    const auto panels = group.first_panel[group.count];
    const bool refill_after = sp4_refill_after();
    if (sp4_single_wave(rows, panels)) {
        const dim3 grid(panels * kSp4WavesPerPanel);
        if (refill_after)
            STRIX_HIP_LAUNCH(Rdna3Layout, sp4_single_wave_kernel<Capacity, Inputs, Refill::after_mma>
                             <<<grid, 32, 0, stream>>>(a, rows, K, w_row_bytes, group, outer, inputs));
        else
            STRIX_HIP_LAUNCH(Rdna3Layout, sp4_single_wave_kernel<Capacity, Inputs><<<grid, 32, 0, stream>>>(
                a, rows, K, w_row_bytes, group, outer, inputs));
    } else if (sp4_stage_live_rows(rows)) {
        const dim3 grid(group.first_panel[group.count], 1U);
        if (refill_after)
            STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<1U, Capacity, true, Inputs, Refill::after_mma>
                             <<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group, outer, inputs));
        else
            STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<1U, Capacity, true, Inputs><<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group, outer,
                                                                                      inputs));
    } else if (row_tiles == 4U) {
        const dim3 grid(group.first_panel[group.count], (rows + 63U) / 64U);
        STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<4U, Capacity, false, Inputs><<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group, outer,
                                                                                       inputs));
    } else if (row_tiles == 2U) {
        const dim3 grid(group.first_panel[group.count], (rows + 31U) / 32U);
        STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<2U, Capacity, false, Inputs><<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group, outer,
                                                                                       inputs));
    } else {
        const dim3 grid(group.first_panel[group.count], (rows + 15U) / 16U);
        STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<1U, Capacity, false, Inputs><<<grid, 128, 0, stream>>>(a, rows, K, w_row_bytes, group, outer,
                                                                                       inputs));
    }
    return hipGetLastError();
}

// One row of one SP4 projection with the round and a store tail (sp4_round_tail_kernel): the row runs the K chain of
// the partial-tile launch gemm_sp4 makes for it, so every stored value and every tail input has the bits of
// gemm_sp4 + Bf16Round + the tail's own launch(es). The caller admits the tail's footprint and its disjointness from
// `a`, the weights and projection.output. nullopt: not that call (STRIX_SP4_LIVE_ROWS=0, K % 128 != 0, no outputs).
template <class Tail>
inline std::optional<hipError_t> gemm_sp4_round_tail(const float* a, unsigned K, const Q8WeightProjection& projection,
                                                     float outer, const Tail& tail, hipStream_t stream) {
    if (!sp4_stage_live_rows(1U) || K == 0U || K % Sp4Operand::kSuperK != 0U || projection.outputs == 0U)
        return std::nullopt;
    const auto w_row_bytes = static_cast<std::size_t>(weight::sp::SP4Storage::row_bytes(K));
    const dim3 grid(sp4_projection_panels(projection.outputs));
    if (sp4_refill_after())
        sp4_round_tail_kernel<Tail, Refill::after_mma><<<grid, 128, 0, stream>>>(a, K, w_row_bytes, projection, outer,
                                                                                  tail);
    else
        sp4_round_tail_kernel<Tail, Refill::incumbent><<<grid, 128, 0, stream>>>(a, K, w_row_bytes, projection, outer,
                                                                                  tail);
    return hipGetLastError();
}

template <unsigned Capacity, class Inputs = SharedInput>
inline hipError_t gemm_sp4(const float* a, unsigned rows, unsigned K, const Q8WeightProjectionGroup<Capacity>& group,
                           const OuterScales<Capacity>& outer, hipStream_t stream, bool wide_block = false,
                           Inputs inputs = {}) {
    return gemm_sp4_tiles(a, rows, K, group, outer, stream, wide_block ? 2U : 1U, inputs);
}

template <unsigned Slices, unsigned Capacity, class Inputs = SharedInput>
inline hipError_t gemm_sp4_split(const float* a, unsigned rows, unsigned K, const Q8WeightProjectionGroup<Capacity>& group,
                                 const OuterScales<Capacity>& outer, std::span<float> partials, hipStream_t stream,
                                 Inputs inputs = {}) {
    static_assert(Capacity <= 32U && (Slices == 2U || Slices == 4U));
    const auto panels = group.first_panel[group.count];
    if (rows == 0U || rows > kSp4SplitKMaxRows || panels == 0U || K % kSp4SplitKStage != 0U ||
        K / kSp4SplitKStage < Slices || partials.size() < sp4_split_k_partial_floats(rows, panels, Slices))
        return hipErrorInvalidValue;
    const auto w_row_bytes = static_cast<std::size_t>(Sp4Operand::Storage::row_bytes(K));
    const dim3 compute(panels, 1U, Slices);
    if (sp4_stage_live_rows(rows))
        STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<Capacity, true, Slices, Inputs><<<compute, 128, 0, stream>>>(
            a, rows, K, w_row_bytes, group, partials.data(), inputs));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, sp4_kernel<Capacity, false, Slices, Inputs><<<compute, 128, 0, stream>>>(
            a, rows, K, w_row_bytes, group, partials.data(), inputs));
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    const dim3 reduce(panels, rows);
    sp4_reduce_kernel<Capacity, Slices><<<reduce, kSp4SplitKPanel, 0, stream>>>(rows, group, outer, partials.data());
    return hipGetLastError();
}

}  // namespace strix::core::f16_tile_gemm::small_m
#endif
