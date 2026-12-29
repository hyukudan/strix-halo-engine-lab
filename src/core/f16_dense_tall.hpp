#pragma once
// Shared dense FP16 GEMM for prefill row batches on v_wmma_f32_16x16x16_f16: y[r][o] = sum_k fp16(x[r][k]) * w[o][k].
//
// Class: FAST (not the exact FP32 chains). Arithmetic contract: x is rounded to FP16 by the _Float16 cast (RNE, finite
// values beyond the FP16 range become inf, NaN stays NaN); the weights are FP16 as stored; per (row tile, column tile)
// one WMMA chain from +0 over the 16-wide k units in ascending order (FP32 accumulation in hardware order).
//
// Geometry (core<TC>): one CTA = 128 rows x 16 TC columns, 8 waves; wave w owns row tile w and all TC column tiles,
// so a row fragment (the only in-loop VALU work: 16 conversions) feeds TC WMMAs.
//   rows    : A fragment = 16 FP32 values of the lane's row, converted in registers (lane = row); never staged.
//   weights : per stage of four k units, thread i of the CTA copies the 64 FP16 weights of column i into LDS (once per
//             CTA, so a weight byte is read from memory once per 128 rows); every wave reads its B fragments from
//             there (lane = output column). The next stage's weights are requested before the current WMMAs.
// The k loop holds two stages per iteration: the accumulators are loop-carried and a back edge costs register moves.
// Cols policy: tile(i) -> ColumnTile for column tile i of the launch (16 consecutive outputs). Dead tiles (padding of
// the last CTA column) must still name readable weights; they are multiplied and never stored. plan() picks the column
// width of the remainder launch (TC 4, 2 or 1) so few such tiles exist.
// Store policy: where a finished sum goes (default RawStore: y[r][c] = sum). An adapter's policy can apply its epilogue
// (scale, bias, residual, a sum with an earlier pass) in the same store, so no second kernel re-reads the raw sums.
//   open(i, ct, c) -> per-lane state for live column tile i of the launch (c = lane's column inside the tile)
//   put(state, r, v): row r < rows, v = the WMMA chain's sum;  close(): once per thread after its last put.
//   Pair mode (the store has Tile and put_pair(state, r, first, second)): the CTA's TC tiles are TC / 2 output tiles,
//   tile t paired with tile t + TC / 2 (two products of the same outputs, e.g. gate and up); open() is called for
//   tile t only and put_pair gets both chains' sums, so a combining epilogue (act(gate) * up) needs no second pass.
//   run(f): calls f(s) with the object that has open/put/close. A policy with several modes switches on its
//   (wave-uniform) mode here and passes a store whose mode is a compile-time constant: no per-element mode branches.
// Row waves with no live row (the CTA past the last row) keep their staging and barrier duties and skip their row
// loads and WMMAs (skip_dead_waves; a wave with at least one live row is unchanged).
// Limits (callers check): in % 128 == 0, rows * in * 4 < 2^32.
#include "strix/env_flags.hpp"

#include <hip/hip_runtime.h>
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip/core/f32_to_x16_fast.cuh"
#include "../hip/weight/arch/gfx1151_sources.hpp"
#include "f16_dense_tall_plan.hpp"
#include "f16_hilo_math.hpp"
#include "register_schedule.hpp"
#include "lowprec_hip/wmma_fragment.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace strix::core::f16_dense_tall {
// Optional ownership for matrix weights / row flags. Constructor unwinding must
// also drain outstanding conversion or product work before releasing storage.
struct DeviceStorageDeleter {
    void operator()(void* p) const noexcept {
        if (p == nullptr) return;
        (void)hipDeviceSynchronize();
        (void)hipFree(p);
    }
};
template <class T> using DeviceStorage = std::unique_ptr<T, DeviceStorageDeleter>;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Short16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using U4 = std::uint32_t __attribute__((ext_vector_type(4)));

inline constexpr unsigned kRows = 128;  // rows per CTA

struct ColumnTile {
    const _Float16* w;  // weight rows of the tile's 16 outputs, [16][in] row-major
    float* y;           // output of row 0 for the tile's first column
    unsigned stride;    // floats between consecutive rows of y
    bool live;          // false: computed, never stored
};

namespace detail {
using GlobalF4 = const Float4 __attribute__((address_space(1), aligned(4)));
using GlobalU4 = const U4 __attribute__((address_space(1), aligned(2)));

__device__ __forceinline__ unsigned uni(unsigned v) {  // wave-uniform value -> scalar register
    return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}
template <class T> __device__ __forceinline__ T* uniform(T* p) {  // wave-uniform pointer -> scalar registers (saddr loads)
    const auto v = reinterpret_cast<std::uintptr_t>(p);
    const auto lo = uni(static_cast<std::uint32_t>(v)), hi = uni(static_cast<std::uint32_t>(v >> 32U));
    return reinterpret_cast<T*>((static_cast<std::uintptr_t>(hi) << 32U) | lo);
}
// The lane's 16 FP32 x values of one A fragment (loads only) and their FP16 form (the core's RNE cast). Split so the
// core can issue the loads one k unit ahead and convert after the WMMAs in between.
struct RowRaw {
    Float4 f[4];
};
__device__ __forceinline__ RowRaw row_raw(const unsigned char* x, std::uint32_t offset) {
    asm("" : "+v"(offset));
    RowRaw r;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) r.f[i] = *(GlobalF4*)(x + offset + 16U * i);
    return r;
}
__device__ __forceinline__ Half16 row_half(const RowRaw& r) {
    Half16 h;
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) h[i] = static_cast<_Float16>(r.f[i / 4U][i % 4U]);
    return h;
}
__device__ __forceinline__ Half16 row_fragment(const unsigned char* x, std::uint32_t offset) { return row_half(row_raw(x, offset)); }
// Scheduling fence: no instruction moves across it (no code is emitted). The core uses it to keep loads ahead of the
// WMMAs that hide their latency; it changes no operand and no order of arithmetic.
__device__ __forceinline__ void sched_fence() { __builtin_amdgcn_sched_barrier(0); }
// B-fragment ring of the core (ahead + 1 slots): slot t % (ahead + 1) must hold fragment t when WMMA t reads it, and
// no later load may overwrite it before. Replays the core's load/read order (compile-time check per width).
constexpr bool b_ring_ok(unsigned tc, unsigned ahead) {
    int slot[17] = {};
    for (unsigned i = 0; i <= ahead && i < 17U; ++i) slot[i] = -1;
    for (unsigned t = 0; t < ahead; ++t) slot[t % (ahead + 1U)] = static_cast<int>(t);
    for (unsigned t = 0; t < tc; ++t) {
        if (t + ahead < tc) {
            const unsigned w = (t + ahead) % (ahead + 1U);
            if (slot[w] >= static_cast<int>(t)) return false;  // would overwrite a fragment not yet read (or this one)
            slot[w] = static_cast<int>(t + ahead);
        }
        if (slot[t % (ahead + 1U)] != static_cast<int>(t)) return false;
    }
    return true;
}
static_assert(b_ring_ok(1, 1) && b_ring_ok(2, 2) && b_ring_ok(4, 2) && b_ring_ok(8, 2) && b_ring_ok(16, 2) && b_ring_ok(16, 3));
// B fragment as 8 dwords (two 16-byte LDS loads), bit-cast to 16 halves only as the WMMA operand: a <16 x half> value
// held across the ring makes gfx11 true16 codegen split and re-pack every dword (v_lshrrev_b32 16 + v_mov_b16 .h per
// dword: 16 no-op VALU per WMMA, measured 1,026 of 1,458 VALU per 64 WMMA in the q8a8 loop). Bits identical either way
// (the same fix as tiled_core.hpp / f16_tile_gemm.hpp / hip_moe_prefill_core2.inc).
using wmma_lds::Frag;
__device__ __forceinline__ Frag staged_fragment(const std::uint32_t* p) {
    return wmma_lds::staged_fragment<U4>(p);
}
template <bool Bf16>
__device__ __forceinline__ Float8 wmma_16x16x16(const std::conditional_t<Bf16, Short16, Half16>& a, const Frag& b, Float8 acc) {
    if constexpr (Bf16) return STRIX_HIP_WMMA_BF16(a, __builtin_bit_cast(Short16, b), acc);
    else return STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, b), acc);
}
}  // namespace detail

// Optional Cols hooks (a policy without them compiles to the code it had):
//   stage(tile, col, unit, nb): the stager's 64 FP16 weights of column `col` of column tile `tile` for the k units
//     [unit, unit + 4) into nb[8], instead of raw FP16 loads from tile(i).w: weights of another stored form are decoded
//     once per (CTA, stage) and every row wave reads the decoded FP16 from LDS.
//   fragment(row, unit) -> Half16: the lane's A fragment of `row` at k unit `unit`, instead of 16 FP32 loads of x.
//   fragment_load(row, unit) -> raw, fragment_half(raw) -> Half16 (optional, with fragment() = their composition):
//     fragment() split in its loads and its arithmetic, like the core's own FP32 x path: the loads of unit u + 1 are
//     issued before the WMMAs of unit u and decoded after them (without the split the decode waits for its loads).
//   kWaves: row waves per CTA (default 8 = 128 rows per weight read); launch with 32 * kWaves threads and
//     grid.x = ceil(rows / (16 * kWaves)). Stagers stay the first 16 * TC threads.
//   kColumnFast = true: grid.x = column block, grid.y = row block (launch dim3(column blocks, row blocks)), so the
//     CTAs of one row block are dispatched together and share its x through L2: x is read from memory about once,
//     not once per column block. Same bits. For launches with several column blocks whose x exceeds the caches
//     (measured on the MiniMax index projection, 6 column blocks, 4096 rows: x re-streamed per block at rows-fast).
// kBf16Wmma = true: use native BF16 16x16x16 WMMA (Short16 operands, exact BF16 weights) instead of FP16 WMMA.
template <class C> inline constexpr bool kBf16Wmma = false;
template <class C> requires requires { C::kBf16Wmma; } inline constexpr bool kBf16Wmma<C> = C::kBf16Wmma;
// kSingleStage = true: loop one stage (kStageUnits) per iteration instead of two (kPanelUnits = 8U), admitting
// in % StageK == 0 (e.g. in % 64 == 0 such as MLA K_b 192) with the exact same ascending K16 WMMA chain.
template <class C> inline constexpr bool kSingleStage = false;
template <class C> requires requires { C::kSingleStage; } inline constexpr bool kSingleStage<C> = C::kSingleStage;
template <class C> using AFrag = std::conditional_t<kBf16Wmma<C>, Short16, Half16>;

template <class C> concept ColsStage = requires(const C& c, U4* nb) { c.stage(0U, 0U, 0U, nb); };
template <class C> concept ColsFragment = requires(const C& c) { { c.fragment(0U, 0U) } -> std::same_as<AFrag<C>>; };
template <class C> concept ColsFragmentSplit =
    ColsFragment<C> && requires(const C& c) { { c.fragment_half(c.fragment_load(0U, 0U)) } -> std::same_as<AFrag<C>>; };
//   stage_load(tile, col, unit) -> raw, stage_decode(raw, nb) (optional, both or neither): stage() split in its
//     global loads and its arithmetic. The core issues the loads after the stage's second barrier and decodes after
//     the stage's WMMAs, so the load latency hides behind them (stage() must equal stage_decode(stage_load())).
template <class C> concept ColsStageSplit = requires(const C& c, U4* nb) { c.stage_decode(c.stage_load(0U, 0U, 0U), nb); };
//   fragment_lo(row, unit) -> AFrag with C::kHiLoBlockUnits and C::kHiLoUnscale (all three or none): hi/lo operand
//     split (f16_hilo_math.hpp). The A fragment of the other hooks (or of x) is the high operand, fragment_lo the low
//     one; the core runs a second chain per tile on the low operand with the same B fragments and stores the merged
//     value (unscale; kHiLoBlockUnits 0 = unblocked, else a multiple of 8 k units, the core's iteration).
//   fragment_lo_half(raw) (optional, with ColsFragmentSplit): derives the low operand from the already-loaded raw
//     activation words without re-reading x.
template <class C> concept ColsHiLo = requires(const C& c) {
    { c.fragment_lo(0U, 0U) } -> std::same_as<AFrag<C>>;
    { C::kHiLoBlockUnits } -> std::convertible_to<unsigned>;
    { C::kHiLoUnscale } -> std::convertible_to<float>;
};
template <class C> concept ColsHiLoSplit =
    ColsHiLo<C> && ColsFragmentSplit<C> && requires(const C& c) {
        { c.fragment_lo_half(c.fragment_load(0U, 0U)) } -> std::same_as<AFrag<C>>;
    };
namespace detail {
// Low chains and block sums of a ColsHiLo policy; empty (no state, no code) for every other policy.
template <class C, unsigned TC> struct HiLoChains {};
template <ColsHiLo C, unsigned TC> struct HiLoChains<C, TC> {
    static_assert(C::kHiLoBlockUnits % 8U == 0U, "hi/lo blocks close on the core's 8-unit iterations");
    Float8 lo[TC] = {};
    Float8 sum[TC] = {};
};
}  // namespace detail
//   stage_half_load(tile, col, unit) -> raw, stage_half_decode(raw, nb) (optional, both or neither; kStageA launches
//     whose LDS is a 32-k stage): the split stage of ONE 32-weight block, k units [unit, unit + 2) into nb[4]. Each
//     decoded weight must have the bits stage_decode gives it.
template <class C> concept ColsStageHalf = requires(const C& c, U4* nb) { c.stage_half_decode(c.stage_half_load(0U, 0U, 0U), nb); };
template <class C> struct StageHalfRaw { using type = int; };
template <ColsStageHalf C> struct StageHalfRaw<C> { using type = decltype(std::declval<const C&>().stage_half_load(0U, 0U, 0U)); };
template <class C> struct StageRaw { using type = int; };
template <ColsStageSplit C> struct StageRaw<C> { using type = decltype(std::declval<const C&>().stage_load(0U, 0U, 0U)); };
template <class C> inline constexpr unsigned kCtaWaves = 8U;
template <class C> requires requires { C::kWaves; } inline constexpr unsigned kCtaWaves<C> = C::kWaves;
// A panel can distribute its column tiles across waves, keeping fewer live accumulators.
template <class C> inline constexpr unsigned kWaveTiles = 0U;
template <class C> requires requires { C::kWaveTiles; } inline constexpr unsigned kWaveTiles<C> = C::kWaveTiles;
template <class C> inline constexpr bool kColumnFast = false;
template <class C> requires requires { C::kColumnFast; } inline constexpr bool kColumnFast<C> = C::kColumnFast;
// Row tiles per wave (default 1). kWaveRowTiles = 2 with kWaveTiles = TC / Groups: wave w owns the two row tiles
// [row0, row0 + 32) and WaveTiles column tiles, so each staged B fragment read from LDS feeds two WMMAs (one per row
// tile) instead of one: half the LDS B traffic per WMMA (the one-row-tile form issues 2 ds_load_b128 per WMMA). Each
// (row tile, column tile) is still ONE chain from +0 over the k units in ascending order with the same A and B operands,
// so every output has the bits of the one-row-tile form. The CTA keeps 16 * kCtaWaves rows and 16 * TC columns (same
// grid, same staging); RowWaves = kCtaWaves / Groups row waves of 32 rows. Not with the panel form, hi/lo or a pair store.
// kWaveRowTiles = 4 (with kStageA only: four waves share each row tile, so A must come from the A stage) with kWaveTiles =
// TC / 4: wave w owns 64 rows x 4 column tiles; one B fragment feeds four WMMAs and one A fragment four (LDS fragment
// reads per WMMA: 1/2 against 1 + 1/16 of the one-row-tile form). Same chains, same bits.
template <class C> inline constexpr unsigned kWaveRowTiles = 1U;
template <class C> requires requires { C::kWaveRowTiles; } inline constexpr unsigned kWaveRowTiles<C> = C::kWaveRowTiles;
// kStageA = true (a ColsFragmentSplit policy; not with the panel form or hi/lo): the CTA's A operand is staged once per
// (CTA, stage of four k units) in LDS next to the weights, as the FP16 fragments the policy's fragment_half returns, and
// every wave reads its A fragments from there. Thread i of the CTA stages rows i % CtaRows, k units 2 (i / CtaRows) and
// + 1 (CtaRows = 16 * kCtaWaves; 2 * CtaRows threads, so each (row, unit) fragment is loaded and decoded exactly once per
// CTA): with kWaveRowTiles = 2 no A row is loaded or decoded by two waves, and the A loads become row-contiguous 32-byte
// pieces. The operand of every WMMA is the same register value fragment_half(fragment_load(row, unit)) the in-register
// path computes (rows past nr read row 0 in both), and every chain keeps its order: same bits. The kernel declares
// StorageA (Storage + the A stage) as its LDS.
// StorageA<TC, CtaRows, 32> (a ColsStageHalf policy): both stages hold 32 k (two k units) instead of 64, so the CTA takes
// 30,720 bytes of LDS instead of 55,296 (128 rows, TC 16) and three or four CTAs fit a work group's LDS instead of two.
// Thread i stages one weight block (stage_half_*) and the ONE A fragment of row i % CtaRows, k unit i / CtaRows; the CTA
// meets its two barriers every two k units. The staged values and every chain's order are those of the 64-k stage.
template <class C> inline constexpr bool kStageA = false;
template <class C> requires requires { C::kStageA; } inline constexpr bool kStageA<C> = C::kStageA;

// kStageLate = true (32-k kStageA launches only): the next stage's weight and A loads are issued after the stage's WMMAs
// instead of before them, so their raw words are not live across the WMMAs, and a 4-row-tile wave reads its B fragments
// with no fragment ahead. The register file drops below 192 (eight waves per SIMD: four 8-wave CTAs per work group, which
// the 30,720-byte LDS admits); the loads' latency is covered by the other waves instead of by this wave's WMMAs. Same
// loads, same decodes, same chains: same bits.
template <class C> inline constexpr bool kStageLate = false;
template <class C> requires requires { C::kStageLate; } inline constexpr bool kStageLate<C> = C::kStageLate;
// kStageHold = true (kStageA launches, not with kStageLate): the next stage's weight and A loads are issued on every
// thread and stage with no branch around them; the last stage re-issues its own stage's loads (readable, cached, never
// stored). With the loads under `stager && more` the raw words reach the decode through a merge with zero, and the
// compiler moves the first decode step of the weight words (the code bias XOR, the scale's pair broadcast) into the load
// branch: every stager then waits for its weight load right after issuing it, ahead of the stage's WMMAs (ISA of the
// q8a8 forms: s_waitcnt vmcnt directly after the load clause). Without the merge the wait stands after the WMMAs, where
// the decode is. Same loads for every stored value, same decodes, same chains: same bits.
template <class C> inline constexpr bool kStageHold = false;
template <class C> requires requires { C::kStageHold; } inline constexpr bool kStageHold<C> = C::kStageHold;

// A store mode with the pair epilogue (see the Store policy notes at the top).
template <class S> concept PairStoreMode = requires(S& s, const typename S::Tile& t) { s.put_pair(t, 0U, 0.0F, 0.0F); };

// Pitch 36 dwords per column: b128 accesses stay aligned and columns rotate banks. 2,304 bytes per column tile.
template <unsigned TC, unsigned StageK = 64U> struct alignas(16) Storage {
    std::uint32_t w[16U * TC][StageK / 2U + 4U];
};
static_assert(sizeof(Storage<16>) == 36864 && sizeof(Storage<8>) == 18432 && sizeof(Storage<4>) == 9216 && sizeof(Storage<1>) == 2304);
// LDS of a kStageA launch: the weight stage plus the A stage, row r's 64 FP16 k values at a[r], the weight stage's pitch
// (36 dwords: a wave's 16 rows rotate through all 64 banks, conflict-free b128 reads). 128 rows: 55,296 bytes.
template <unsigned TC, unsigned CtaRows, unsigned StageK = 64U> struct alignas(16) StorageA : Storage<TC, StageK> {
    std::uint32_t a[CtaRows][StageK / 2U + 4U];
};
static_assert(sizeof(StorageA<16, 128>) == 55296 && sizeof(StorageA<16, 128, 32>) == 30720);

struct RawStore {
    struct Tile {
        float* y;
        unsigned stride, c;
    };
    __device__ __forceinline__ Tile open(unsigned, const ColumnTile& ct, unsigned c) const {
        return {detail::uniform(ct.y), detail::uni(ct.stride), c};
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float v) const { t.y[static_cast<std::size_t>(r) * t.stride + t.c] = v; }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

// Host side: launches that cover `tiles` column tiles of `rows` rows. 16-tile CTA columns first; the remainder
// (rest < 16 tiles) in one launch of `tc`-tile columns, `gy` of them. small_tail = false is the previous rule (always
// 4-tile columns). The rule is the measured one (in = 1024): a 1- or 2-tile remainder runs fastest in 1-tile columns
// at every row count; up to 256 rows the launch is latency-bound and 2-tile columns win for every larger remainder;
// with more rows 2-tile columns win up to 5 tiles and 4-tile columns from 6.
struct Plan {
    unsigned full = 0;        // grid.y of the core<16> launch (0: none), tile0 = 0
    unsigned tc = 0, gy = 0;  // remainder launch core<tc>, grid.y = gy, tile0 = 16 * full (tc = 0: none)
};
inline Plan plan(unsigned tiles, unsigned rows, bool small_tail) {
    Plan p;
    p.full = tiles / 16U;
    const unsigned rest = tiles % 16U;
    if (!rest) return p;
    p.tc = 4U;
    p.gy = (rest + 3U) / 4U;
    if (!small_tail) return p;
    p.tc = rest <= 2U ? 1U : (rows <= 2U * kRows || rest <= 5U) ? 2U : 4U;
    p.gy = (rest + p.tc - 1U) / p.tc;
    return p;
}
// STRIX_F16_DENSE_TAIL (default on; 0 = previous behaviour): remainder launch sized by plan(), idle row waves skip
// their WMMAs. Results are bit-identical either way.
inline bool tail_policy() {
    static const bool on = envcfg::flag("STRIX_F16_DENSE_TAIL", true);
    return on;
}
// STRIX_F16_DENSE_R16_WMMA (default on; 0 = incumbent 8-wave 128-row CTA): specialized M<=16 (one WMMA row tile)
// zero-LDS, zero-barrier register-streaming dense FP16 WMMA core. Bit-identical to core<TC>.
inline bool r16_wmma_enabled() {
    static const bool on = envcfg::flag("STRIX_F16_DENSE_R16_WMMA", true);
    return on;
}
inline constexpr unsigned kR16Waves = 2U;  // 2 waves x 1 column tile = 32 outputs/CTA (16 outputs/wave)

// Specialized M <= 16 (one 16x16x16 FP16 WMMA row tile) core: zero LDS and zero barriers. Every wave owns one column
// tile (16 outputs) and decodes its own lane's column weights directly into registers, avoiding the 7/8 idle waves and
// LDS roundtrip of core<TC> at nr <= 16. Every output runs the exact same ascending K16 WMMA chain from +0 as core<TC>.
template <unsigned R16Waves = kR16Waves, bool UseHalf = false, class Cols, class Store = RawStore>
__device__ __forceinline__ void core_r16(const float* x, unsigned in, unsigned nr, unsigned total_tiles, Cols cols, Store store = {}) {
    static_assert(!ColsHiLo<Cols>, "hi/lo policies keep core<TC>");
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U, c = lane & 15U;
    const unsigned tile = blockIdx.x * R16Waves + wave;
    if (tile >= total_tiles) return;
    const unsigned units = detail::uni(in) / 16U;
    const auto* xb = reinterpret_cast<const unsigned char*>(detail::uniform(x));
    const std::uint32_t xr = c < nr ? c : 0U, xo = xr * in * 4U;
    const auto frag_load = [&](unsigned unit) __attribute__((always_inline)) {
        if constexpr (ColsFragmentSplit<Cols>) return cols.fragment_load(xr, unit);
        else if constexpr (ColsFragment<Cols>) return cols.fragment(xr, unit);
        else return detail::row_raw(xb, xo + unit * 64U);
    };
    const auto frag_half = [&](const auto& raw) __attribute__((always_inline)) {
        if constexpr (ColsFragmentSplit<Cols>) return cols.fragment_half(raw);
        else if constexpr (ColsFragment<Cols>) return raw;
        else return detail::row_half(raw);
    };
    Float8 acc{};
    auto ar = frag_load(0U);
    if constexpr (UseHalf && ColsStageHalf<Cols>) {
        auto sraw = cols.stage_half_load(tile, c, 0U);
        for (unsigned u0 = 0; u0 < units; u0 += 2U) {
            U4 nb[4];
            cols.stage_half_decode(sraw, nb);
            const bool more = u0 + 2U < units;
            if (more) sraw = cols.stage_half_load(tile, c, u0 + 2U);
#pragma unroll
            for (unsigned kk = 0; kk < 2U; ++kk) {
                const Half16 a = frag_half(ar);
                if (kk + 1U < 2U || more) ar = frag_load(u0 + kk + 1U);
                const struct { U4 l, h; } b{nb[2U * kk], nb[2U * kk + 1U]};
                acc = STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, b), acc);
            }
        }
    } else if constexpr (ColsStageSplit<Cols>) {
        auto sraw = cols.stage_load(tile, c, 0U);
        for (unsigned u0 = 0; u0 < units; u0 += 4U) {
            U4 nb[8];
            cols.stage_decode(sraw, nb);
            const bool more = u0 + 4U < units;
            if (more) sraw = cols.stage_load(tile, c, u0 + 4U);
#pragma unroll
            for (unsigned kk = 0; kk < 4U; ++kk) {
                const Half16 a = frag_half(ar);
                if (kk + 1U < 4U || more) ar = frag_load(u0 + kk + 1U);
                const struct { U4 l, h; } b{nb[2U * kk], nb[2U * kk + 1U]};
                acc = STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, b), acc);
            }
        }
    } else {
        const auto* wp = ColsStage<Cols> ? nullptr : reinterpret_cast<const unsigned char*>(cols.tile(tile).w) +
                                                         static_cast<std::size_t>(c) * in * 2U;
        for (unsigned u0 = 0; u0 < units; u0 += 4U) {
            U4 nb[8];
            if constexpr (ColsStage<Cols>) cols.stage(tile, c, u0, nb);
            else ::strix::weight::hip::RawF16Source::stage(wp, u0, nb);
            const bool more = u0 + 4U < units;
#pragma unroll
            for (unsigned kk = 0; kk < 4U; ++kk) {
                const Half16 a = frag_half(ar);
                if (kk + 1U < 4U || more) ar = frag_load(u0 + kk + 1U);
                const struct { U4 l, h; } b{nb[2U * kk], nb[2U * kk + 1U]};
                acc = STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, b), acc);
            }
        }
    }
    store.run([&](auto& s) __attribute__((always_inline)) {
        const ColumnTile ct = cols.tile(tile);
        if (detail::uni(ct.live ? 1U : 0U)) {
            const auto st = s.open(tile, ct, c);
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const unsigned r = 2U * j + (lane >> 4U);
                if (r < nr) s.put(st, r, acc[j]);
            }
        }
        s.close();
    });
}

template <unsigned TC, class Cols, class Store = RawStore, unsigned StageK>
__device__ __forceinline__ void core(const float* x, unsigned in, unsigned nr, Cols cols, Storage<TC, StageK>& lds, Store store = {},
                                     bool skip_dead_waves = true) {
    constexpr unsigned WaveTiles = kWaveTiles<Cols> ? kWaveTiles<Cols> : TC;
    constexpr unsigned RowTiles = kWaveRowTiles<Cols>;
    constexpr unsigned Groups = TC / WaveTiles, RowWaves = kCtaWaves<Cols> / Groups;
    static_assert(TC % WaveTiles == 0U && kCtaWaves<Cols> % Groups == 0U);
    static_assert(legal_cta_geometry(kCtaWaves<Cols>, TC),
                  "f16_dense_tall::core requires Wave32 CTA with 32 * kWaves >= 16 * TC stager threads");
    // the 2- and 4-row-tile limits are asserted in their own store branch below; 4 row tiles read A from the A stage only
    static_assert(RowTiles == 1U || RowTiles == 2U || (RowTiles == 4U && kStageA<Cols>));
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U, c = lane & 15U;
    const unsigned rblock = kColumnFast<Cols> ? blockIdx.y : blockIdx.x, cblock = kColumnFast<Cols> ? blockIdx.x : blockIdx.y;
    // Two row tiles: the wave-uniform row and column origins live in scalar registers (VGPR budget of the 2 x 8 form).
    const unsigned row0 = RowTiles >= 2U ? detail::uni(rblock * (16U * RowTiles * RowWaves) + (wave / Groups) * (16U * RowTiles))
                                         : rblock * (16U * RowTiles * RowWaves) + (wave / Groups) * (16U * RowTiles);
    const unsigned tile_first = RowTiles >= 2U ? detail::uni((wave % Groups) * WaveTiles) : (wave % Groups) * WaveTiles;
    const unsigned units = detail::uni(in) / 16U;
    const auto* xb = reinterpret_cast<const unsigned char*>(detail::uniform(x));
    // Rows past nr read row 0 (their sums are never stored).
    const std::uint32_t xr = row0 + c < nr ? row0 + c : 0U, xo = xr * in * 4U;
    // Second row tile of a kWaveRowTiles = 2 wave (rows row0 + 16 .. row0 + 31; unused otherwise).
    [[maybe_unused]] const std::uint32_t xr1 = row0 + 16U + c < nr ? row0 + 16U + c : 0U, xo1 = xr1 * in * 4U;
    // A fragment in two steps: frag_load issues the loads (the policy's split load, its fragment, or the 16 FP32 x
    // values), frag_half gives the WMMA operand (the policy's decode, identity, or the core's RNE cast). The loads of
    // unit u + 1 are issued before the WMMAs of unit u and converted after them.
    const auto frag_load = [&](unsigned unit) __attribute__((always_inline)) {
        if constexpr (ColsFragmentSplit<Cols>) return cols.fragment_load(xr, unit);
        else if constexpr (ColsFragment<Cols>) return cols.fragment(xr, unit);
        else return detail::row_raw(xb, xo + unit * 64U);
    };
    [[maybe_unused]] const auto frag_load1 = [&](unsigned unit) __attribute__((always_inline)) {
        if constexpr (ColsFragmentSplit<Cols>) return cols.fragment_load(xr1, unit);
        else if constexpr (ColsFragment<Cols>) return cols.fragment(xr1, unit);
        else return detail::row_raw(xb, xo1 + unit * 64U);
    };
    const auto frag_half = [&](const auto& raw) __attribute__((always_inline)) {
        if constexpr (ColsFragmentSplit<Cols>) return cols.fragment_half(raw);
        else if constexpr (ColsFragment<Cols>) return raw;
        else return detail::row_half(raw);
    };
    // Stager role: thread tid owns column tid of the CTA's column block.
    const bool stager = tid < 16U * TC;
    const unsigned stile = cblock * TC + (stager ? tid / 16U : 0U);
    const auto* wp = ColsStage<Cols> ? nullptr : reinterpret_cast<const unsigned char*>(cols.tile(stile).w) +
                                                     static_cast<std::size_t>(tid & 15U) * in * 2U;
    [[maybe_unused]] U4 nb[8];
    [[maybe_unused]] const auto fetch = [&](unsigned unit) __attribute__((always_inline)) {
        if constexpr (ColsStage<Cols>) {
            cols.stage(stile, tid & 15U, unit, nb);
        } else {
            // Every existing raw-F16 Columns policy receives this default source.
            ::strix::weight::hip::RawF16Source::stage(wp,unit,nb);
        }
    };
    // A wave with no live row keeps its staging and barrier duties and skips its row loads and WMMAs.
    const bool idle = detail::uni(skip_dead_waves && row0 >= nr ? 1U : 0U) != 0U;
    Float8 acc[RowTiles * WaveTiles] = {};  // row tile rt, column tile t: acc[rt * WaveTiles + t]
    [[maybe_unused]] detail::HiLoChains<Cols, WaveTiles> hl;  // ColsHiLo only: low chains and block sums

    constexpr unsigned kStageUnits = StageK / 16U;
    constexpr unsigned kPanelUnits = kSingleStage<Cols> ? kStageUnits : 8U;
    constexpr bool Panel = Groups > 1U && RowTiles == 1U;
    // Two row tiles: each B fragment covers two WMMAs, so one fragment ahead keeps the same LDS lead (fewer VGPRs).
    constexpr bool LateLoads = kStageA<Cols> && StageK == 32U && kStageLate<Cols>;  // see kStageLate
    constexpr bool HoldLoads = kStageA<Cols> && kStageHold<Cols> && !LateLoads;  // see kStageHold
    constexpr unsigned kAhead = LateLoads && RowTiles == 4U ? 0U : WaveTiles == 1U || RowTiles >= 2U ? 1U : 2U;
    // kStageA: the A stage in LDS (see kStageA). Thread tid stages row sa_row of the CTA, k units sa_unit and + 1.
    constexpr bool StageA = kStageA<Cols>;
    constexpr unsigned CtaRows = 16U * kCtaWaves<Cols>;
    constexpr bool HalfStage = StageA && StageK == 32U;  // 32-k weight and A stages (StorageA<TC, CtaRows, 32>)
    [[maybe_unused]] std::uint32_t (*lda)[StageK / 2U + 4U] = nullptr;
    [[maybe_unused]] unsigned sa_row = 0U, sa_unit = 0U, sa_xr = 0U, la_row = 0U;
    if constexpr (StageA) {
        static_assert(ColsFragmentSplit<Cols> && !Panel && !ColsHiLo<Cols> && CtaRows % 64U == 0U &&
                      (StageK == 64U || (StageK == 32U && ColsStageHalf<Cols>)));
        lda = static_cast<StorageA<TC, CtaRows, StageK>&>(lds).a;
        sa_row = tid % CtaRows;
        sa_unit = detail::uni((kStageUnits / 2U) * (tid / CtaRows));  // wave-uniform: 64-k stage 0/2, 32-k stage 0/1
        sa_xr = rblock * CtaRows + sa_row < nr ? rblock * CtaRows + sa_row : 0U;  // the in-register path's row rule
        la_row = (wave / Groups) * (16U * RowTiles) + c;                          // the lane's row inside the A stage
    }
    decltype(frag_load(0U)) ar{};
    if constexpr (!Panel && !StageA) ar = frag_load(0U);
    [[maybe_unused]] decltype(frag_load(0U)) ar1{};
    if constexpr (RowTiles == 2U && !StageA) ar1 = frag_load1(0U);
    static_assert(kPanelUnits % kStageUnits == 0U && (Panel || StageK == 64U || HalfStage));
    // A fragment of k unit kk of the current stage from the A stage (row la_row + offset of the CTA's rows).
    [[maybe_unused]] const auto staged_a = [&](unsigned kk, unsigned offset) __attribute__((always_inline)) {
        return __builtin_bit_cast(Half16, detail::staged_fragment(&lda[la_row + offset][kk * 8U]));
    };
    const auto multiply_unit = [&](unsigned u0, unsigned kk, bool more) __attribute__((always_inline)) {
        using FragA = AFrag<Cols>;
        constexpr bool Bf16 = kBf16Wmma<Cols>;
        FragA a;
        if constexpr (StageA) a = staged_a(kk, 0U);
        else a = Panel ? frag_half(frag_load(u0 + kk)) : frag_half(ar);
        [[maybe_unused]] FragA a1;
        if constexpr (RowTiles >= 2U) {
            if constexpr (StageA) a1 = staged_a(kk, 16U);
            else a1 = frag_half(ar1);
        }
        [[maybe_unused]] FragA a23[2];  // row tiles 2 and 3 of a 4-row-tile wave (A stage only)
        if constexpr (RowTiles == 4U) a23[0] = staged_a(kk, 32U), a23[1] = staged_a(kk, 48U);
        [[maybe_unused]] FragA al;
        if constexpr (ColsHiLoSplit<Cols>) al = cols.fragment_lo_half(ar);
        else if constexpr (ColsHiLo<Cols>) al = cols.fragment_lo(xr, u0 + kk);
        if constexpr (!Panel && !StageA) {
            if (kk + 1U < kStageUnits || more) {
                ar = frag_load(u0 + kk + 1U);
                if constexpr (RowTiles == 2U) ar1 = frag_load1(u0 + kk + 1U);
            }
        }
        detail::sched_fence();
        if constexpr (Panel) {
#pragma unroll
            for (unsigned t = 0; t < WaveTiles; ++t) {
                const auto b = detail::staged_fragment(&lds.w[16U * (tile_first + t) + c][kk * 8U]);
                detail::sched_fence();
                acc[t] = detail::wmma_16x16x16<Bf16>(a, b, acc[t]);
                detail::sched_fence();
            }
        } else {
            detail::Frag b[kAhead + 1U];  // 8 dwords each; Half16/Short16 only at the WMMA (see staged_fragment)
#pragma unroll
            for (unsigned t = 0; t < kAhead; ++t) b[t] = detail::staged_fragment(&lds.w[16U * (tile_first + t) + c][kk * 8U]);
            detail::sched_fence();
#pragma unroll
            for (unsigned t = 0; t < WaveTiles; ++t) {
                if (t + kAhead < WaveTiles) b[(t + kAhead) % (kAhead + 1U)] = detail::staged_fragment(&lds.w[16U * (tile_first + t + kAhead) + c][kk * 8U]);
                acc[t] = detail::wmma_16x16x16<Bf16>(a, b[t % (kAhead + 1U)], acc[t]);
                // the same B fragment, second row tile (its own chain: same operands as a one-row-tile wave's)
                if constexpr (RowTiles >= 2U)
                    acc[WaveTiles + t] = detail::wmma_16x16x16<Bf16>(a1, b[t % (kAhead + 1U)], acc[WaveTiles + t]);
                if constexpr (RowTiles == 4U) {  // row tiles 2 and 3: their own chains on the same B fragment
                    acc[2U * WaveTiles + t] = detail::wmma_16x16x16<Bf16>(a23[0], b[t % (kAhead + 1U)], acc[2U * WaveTiles + t]);
                    acc[3U * WaveTiles + t] = detail::wmma_16x16x16<Bf16>(a23[1], b[t % (kAhead + 1U)], acc[3U * WaveTiles + t]);
                }
                if constexpr (ColsHiLo<Cols>) hl.lo[t] = detail::wmma_16x16x16<Bf16>(al, b[t % (kAhead + 1U)], hl.lo[t]);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                if constexpr (requires { cols.capture_partial(acc[t]); }) cols.capture_partial(acc[t]);
#endif
                detail::sched_fence();
            }
        }
    };
    const auto multiply_stage = [&](unsigned u0, bool more) __attribute__((always_inline)) {
        if (idle) return;
        if constexpr (Panel) {
#pragma unroll 1
            for (unsigned kk = 0; kk < kStageUnits; ++kk) multiply_unit(u0, kk, more);
        } else {
#pragma unroll
            for (unsigned kk = 0; kk < kStageUnits; ++kk) multiply_unit(u0, kk, more);
        }
    };
    if constexpr (!Panel) {
        if (stager) {
            if constexpr (HalfStage) cols.stage_half_decode(cols.stage_half_load(stile, tid & 15U, 0U), nb);
            else if constexpr (ColsStageSplit<Cols>) cols.stage_decode(cols.stage_load(stile, tid & 15U, 0U), nb);
            else fetch(0U);
        }
    }
    // kStageA: the thread's two A fragments of the current stage (decoded; the next stage's raw loads are per stage).
    [[maybe_unused]] Half16 sa_h0{}, sa_h1{};
    // The multi-row-tile and A-stage forms decode the next stage's weights (and A fragments) on every thread and stage,
    // also where they are never stored (non-stager threads, the last stage: decoded from the zero raw words): a decode
    // under `stager && more` keeps the previous nb[8] (32 VGPRs) and A halves (16) live across the stage's WMMAs as the
    // value of the untaken branch (measured: 2 x 8 form at the 256-VGPR cap). The stored values are the same.
    constexpr bool DecodeAlways = RowTiles >= 2U || StageA;
    if constexpr (StageA) {
        sa_h0 = cols.fragment_half(cols.fragment_load(sa_xr, sa_unit));
        if constexpr (!HalfStage) sa_h1 = cols.fragment_half(cols.fragment_load(sa_xr, sa_unit + 1U));
    }
    // Each stager decodes one 32-weight block. With 64 columns both
    // slices fit in LDS. The 128-column form streams the same two slices
    // through one LDS image. Each wave retains two output accumulators.
    // The split schedule's raw words live across the stage loop, not inside one stage. Declared per stage, the words
    // reach stage_decode through a merge of the load with a constant (the `stager && more` arm against zero), and the
    // compiler moves the first decode step of a scalar word (the q8a8 code-bias XOR of the fifth dword) into the load
    // arm: every stager then waits for the weight load it has just issued, ahead of the stage's WMMAs (ISA: s_waitcnt
    // vmcnt directly after the load clause). Carried over the loop the other arm is the previous stage's words, so no
    // decode step folds into the load arm and the wait stands where the decode is, after the WMMAs. The words are
    // read only under the condition that loaded them in the same stage: same loads, same decodes, same chains.
    // The half-stage (32-k) forms carry their own raw type; one declaration serves both.
    // kStageWaitBehindWmma = false (register_schedule.hpp): each stage starts from the zero words again, which is
    // the per-stage declaration (the incumbent schedule; nothing is carried into the next stage).
    [[maybe_unused]] typename std::conditional_t<HalfStage, StageHalfRaw<Cols>, StageRaw<Cols>>::type sraw{};
    for (unsigned base = 0; base < units; base += kPanelUnits) {
#pragma unroll
        for (unsigned s = 0; s < kPanelUnits / kStageUnits; ++s) {
            const unsigned u0 = base + kStageUnits * s;
            const bool more = u0 + kStageUnits < units;
            if constexpr (!kStageWaitBehindWmma) sraw = {};
            __syncthreads();
            if constexpr (Panel) {
                static_assert(ColsStage<Cols> && !ColsHiLo<Cols>);
                constexpr unsigned columns = 16U * TC, parts = StageK / 32U;
                const unsigned col = tid % columns, part = tid / columns;
                if (tid < columns * parts) {
                    cols.stage_block(cblock * TC + col / 16U, col % 16U, u0 + 2U * part,
                                     reinterpret_cast<U4*>(&lds.w[col][16U * part]));
                }
                __syncthreads();
                multiply_stage(u0, more);
            } else {
                if (stager) {
#pragma unroll
                    for (unsigned i = 0; i < StageK / 8U; ++i) *reinterpret_cast<U4*>(&lds.w[tid][4U * i]) = nb[i];
                }
                if constexpr (HalfStage) {
                    struct Pieces { U4 p[2]; };
                    const Pieces h0 = __builtin_bit_cast(Pieces, sa_h0);
                    auto* dst = reinterpret_cast<U4*>(&lda[sa_row][8U * sa_unit]);
                    dst[0] = h0.p[0], dst[1] = h0.p[1];
                } else if constexpr (StageA) {
                    struct Pieces { U4 p[2]; };
                    const Pieces h0 = __builtin_bit_cast(Pieces, sa_h0), h1 = __builtin_bit_cast(Pieces, sa_h1);
                    auto* dst = reinterpret_cast<U4*>(&lda[sa_row][8U * sa_unit]);
                    dst[0] = h0.p[0], dst[1] = h0.p[1], dst[2] = h1.p[0], dst[3] = h1.p[1];
                }
                __syncthreads();
                [[maybe_unused]] decltype(frag_load(0U)) sa_r0{}, sa_r1{};
                if constexpr (HoldLoads) {  // see kStageHold: no branch, the last stage re-issues its own loads
                    const unsigned un = more ? u0 + kStageUnits : u0;
                    if constexpr (HalfStage) sraw = cols.stage_half_load(stile, tid & 15U, un);
                    else sraw = cols.stage_load(stile, tid & 15U, un);
                    sa_r0 = cols.fragment_load(sa_xr, un + sa_unit);
                    if constexpr (!HalfStage) sa_r1 = cols.fragment_load(sa_xr, un + sa_unit + 1U);
                } else if constexpr (!LateLoads) {
                    if (stager && more) {
                        if constexpr (HalfStage) sraw = cols.stage_half_load(stile, tid & 15U, u0 + kStageUnits);
                        else if constexpr (ColsStageSplit<Cols>) sraw = cols.stage_load(stile, tid & 15U, u0 + kStageUnits);
                        else fetch(u0 + kStageUnits);
                    }
                    if constexpr (StageA) {
                        if (more) {
                            sa_r0 = cols.fragment_load(sa_xr, u0 + kStageUnits + sa_unit);
                            if constexpr (!HalfStage) sa_r1 = cols.fragment_load(sa_xr, u0 + kStageUnits + sa_unit + 1U);
                        }
                    }
                }
                asm volatile("" ::: "memory");  // retain the legacy issue-ahead schedule
                detail::sched_fence();
                multiply_stage(u0, more);
                if constexpr (LateLoads) {  // the same loads, issued after the WMMAs (kStageLate)
                    static_assert(16U * TC == 32U * kCtaWaves<Cols>, "kStageLate expects every CTA thread to stage");
                    detail::sched_fence();
                    // Local raw values (not loop-carried sraw) keep the 9-VGPR weight buffer out of the WMMA live set.
                    // Branchless un re-issues u0 on the last stage (in-bounds, cached, never stored) so weight and A8
                    // loads issue together in one burst before any s_waitcnt/decode; inner unrolled stages are always < units.
                    const unsigned un = (s + 1U < kPanelUnits / kStageUnits || more) ? u0 + kStageUnits : u0;
                    const auto late_sraw = cols.stage_half_load(stile, tid & 15U, un);
                    const auto late_sa_r0 = cols.fragment_load(sa_xr, un + sa_unit);
                    detail::sched_fence();
                    cols.stage_half_decode(late_sraw, nb);
                    sa_h0 = cols.fragment_half(late_sa_r0);
                } else {
                    if constexpr (HalfStage) {
                        cols.stage_half_decode(sraw, nb);
                    } else if constexpr (ColsStageSplit<Cols>) {
                        if constexpr (DecodeAlways) cols.stage_decode(sraw, nb);
                        else if (stager && more) cols.stage_decode(sraw, nb);
                    }
                    if constexpr (StageA) {
                        sa_h0 = cols.fragment_half(sa_r0);
                        if constexpr (!HalfStage) sa_h1 = cols.fragment_half(sa_r1);
                    }
                }
            }
        }
        // Hi/lo blocked: after every kHiLoBlockUnits units and the last one, s = s + (h + l * unscale), chains to +0.
        if constexpr (ColsHiLo<Cols>) {
            static_assert(!kSingleStage<Cols> || Cols::kHiLoBlockUnits == 0U,
                          "blocked ColsHiLo closes on 8-unit panels and is not paired with kSingleStage");
            if constexpr (Cols::kHiLoBlockUnits != 0U) {
                if (f16_hilo::merge_after(base + 7U, units, Cols::kHiLoBlockUnits)) {
#pragma unroll
                    for (unsigned t = 0; t < WaveTiles; ++t) {
#pragma unroll
                        for (unsigned j = 0; j < 8U; ++j)
                            hl.sum[t][j] = hl.sum[t][j] + f16_hilo::merge(acc[t][j], hl.lo[t][j], Cols::kHiLoUnscale);
                        acc[t] = Float8{};
                        hl.lo[t] = Float8{};
                    }
                }
            }
        }
    }
    // Hi/lo: the stored value is the merged one (blocked: the block sum; unblocked: h + l * unscale).
    if constexpr (ColsHiLo<Cols>) {
#pragma unroll
        for (unsigned t = 0; t < WaveTiles; ++t) {
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j)
                acc[t][j] = Cols::kHiLoBlockUnits != 0U ? hl.sum[t][j] : f16_hilo::merge(acc[t][j], hl.lo[t][j], Cols::kHiLoUnscale);
        }
    }
    // acc[t][j] -> row row0 + 2 j + lane / 16, column 16 t + lane % 16. The policy's run() instantiates this loop once
    // per store mode it has, so a mode is chosen once per wave and never per element.
    store.run([&](auto& s) __attribute__((always_inline)) {
        // Pair store (the mode has put_pair): tile t and tile t + TC / 2 hold two products of the same outputs (for
        // example gate and up); open() sees tile t, put_pair gets both sums of the same lane slot. Same WMMA chains.
        if constexpr (requires { s.put_wave(acc, tile_first, row0, nr, lane); }) {
            static_assert(WaveTiles == 4U && RowTiles == 4U);
            s.put_wave(acc, cblock * TC + tile_first, row0, nr, lane);
        } else if constexpr (PairStoreMode<std::remove_cvref_t<decltype(s)>>) {
            static_assert(TC == WaveTiles && TC % 2U == 0U && RowTiles == 1U, "a pair store needs both halves in the same wave");
#pragma unroll
            for (unsigned t = 0; t < TC / 2U; ++t) {
                const ColumnTile ct = cols.tile(cblock * TC + t);
                if (!detail::uni(ct.live ? 1U : 0U)) continue;
                const auto st = s.open(cblock * TC + t, ct, c);
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const unsigned r = row0 + 2U * j + (lane >> 4U);
                    if (r < nr) s.put_pair(st, r, acc[t][j], acc[t + TC / 2U][j]);
                }
            }
        } else if constexpr (RowTiles >= 2U) {
            // Asserted here, inside the branch only these forms instantiate: evaluating these constant expressions on
            // the common path moved the machine code of untouched one-row-tile instantiations (hi/lo panels, ISA diff).
            // CTA rows stay 16 * kCtaWaves (Groups == RowTiles); the B ring is checked at the form's lead (one; kStageLate
            // 4-row-tile waves: none).
            static_assert(Groups == RowTiles && WaveTiles >= 2U && !ColsHiLo<Cols> && detail::b_ring_ok(WaveTiles, kAhead));
#pragma unroll
            for (unsigned t = 0; t < WaveTiles; ++t) {
                const unsigned tile = cblock * TC + tile_first + t;
                const ColumnTile ct = cols.tile(tile);
                if (!detail::uni(ct.live ? 1U : 0U)) continue;
                const auto st = s.open(tile, ct, c);
#pragma unroll
                for (unsigned rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) {
                        const unsigned r = row0 + 16U * rt + 2U * j + (lane >> 4U);
                        if (r < nr) s.put(st, r, acc[rt * WaveTiles + t][j]);
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned t = 0; t < WaveTiles; ++t) {
                const unsigned tile = cblock * TC + tile_first + t;
                const ColumnTile ct = cols.tile(tile);
                if (!detail::uni(ct.live ? 1U : 0U)) continue;
                const auto st = s.open(tile, ct, c);
                if constexpr (requires { s.put_fragment(st, row0, lane, nr, acc[t]); }) {
                    s.put_fragment(st, row0, lane, nr, acc[t]);
                } else {
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) {
                        const unsigned r = row0 + 2U * j + (lane >> 4U);
                        if (r < nr) s.put(st, r, acc[t][j]);
                    }
                }
            }
        }
        s.close();
    });
}

// x16 tile form (shared; same bits as the FP32 x path): x rounded to FP16 ONCE by the core's own cast (RNE) into
// k-tile-major tiles, element (g, r, j) at (g * rows + r) * 64 + j for input k = 64 g + j. A CTA stage then reads 128
// rows x 128 contiguous bytes instead of 128 FP32 rows `in` floats apart, and the core's per-fragment conversions go
// away. Measured (MiniMax index projection, 4096 x 6144 -> 384): rows-major FP32 x streamed at 93-114 GB/s with
// 16-32 CTAs, the tiles at ~214 GB/s; WMMA alone 0.54 ms = ~73 % of the WMMA peak. Pays from ~2048 rows (below, x fits
// the MALL and the direct form wins). Workspace: x16_bytes(rows, in). The launch is column-fast (kColumnFast), so the
// column blocks of one row block share its tiles through L2.
inline constexpr unsigned kX16Rows = 2048;  // measured crossover (MiniMax index projection ABAB: 1024 direct, 2048 x16)
inline std::size_t x16_bytes(unsigned rows, unsigned in) { return static_cast<std::size_t>(rows) * in * 2U; }
// Tile quantiser of the producers (Q::apply on the lane's 8 FP32 values before the FP16 cast). TileRne = the core's
// cast alone (the x16 contract above); a4_tiles::Emu<G, Rotate> = the A4 groups of the W4A4 class (gate emulation).
struct TileRne {
    template <class V8> __device__ __forceinline__ static void apply(V8&) {}
};
// TileRne4 uses four inputs per thread. Other policies use eight inputs per thread (in % 64 == 0; a quantiser with lane groups needs in % 128 == 0).
template <class Q = TileRne> __global__ __launch_bounds__(256) void x16_tiles_kernel(const float* __restrict__ x, _Float16* __restrict__ xt,
                                                                                    unsigned rows, unsigned in) {
    if constexpr (std::is_same_v<Q, TileRne4>) {
        TileRne4::apply_tile(x, xt, rows, in);
    } else {
        const unsigned chunks = in / 8U;
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
        if (i >= static_cast<std::size_t>(rows) * chunks) return;
        const unsigned r = static_cast<unsigned>(i / chunks), c = static_cast<unsigned>(i % chunks);
        const float4 a = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in + c * 8U);
        const float4 b = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(r) * in + c * 8U + 4U);
        using H8 = _Float16 __attribute__((ext_vector_type(8)));
        using F8 = float __attribute__((ext_vector_type(8)));
        F8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        Q::apply(v);
        const H8 h = {static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]), static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3]),
                      static_cast<_Float16>(v[4]), static_cast<_Float16>(v[5]), static_cast<_Float16>(v[6]), static_cast<_Float16>(v[7])};
        *reinterpret_cast<H8*>(xt + (static_cast<std::size_t>(c / 8U) * rows + r) * 64U + (c % 8U) * 8U) = h;
    }
}
template <class Q = TileRne> inline void enqueue_x16_tiles(const float* x, _Float16* xt, unsigned rows, unsigned in, hipStream_t s) {
    if constexpr (std::is_same_v<Q, TileRne4>) {
        if (rows && in >= 64U)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, x16_tiles_kernel<Q>, dim3((rows - 1U) / 16U + 1U, in / 64U),
                                 dim3(256), 0, s, x, xt, rows, in);
        return;
    }
    const std::size_t n = static_cast<std::size_t>(rows) * (in / 8U);
    if (n) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, x16_tiles_kernel<Q>, dim3(static_cast<unsigned>((n + 255U) / 256U)), dim3(256), 0, s, x, xt, rows, in);
}

template<class Q> __global__ __launch_bounds__(256) void gather_x16_tiles_kernel(
    const float* x, const unsigned* indices, _Float16* xt, unsigned rows, unsigned in) {
    Q::apply_tile(x, xt, rows, in, indices);
}

inline void enqueue_gather_x16_tiles(const float* x, const unsigned* indices, _Float16* xt,
                                     unsigned rows, unsigned in, hipStream_t s) {
    if (rows && in >= 64U)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather_x16_tiles_kernel<TileRne4>, dim3((rows - 1U) / 16U + 1U, in / 64U),
                             dim3(256), 0, s, x, indices, xt, rows, in);
}

// x16 tiles of an elementwise producer: element (r, k) = fp16_rne(F::apply(a[r][k], b[r][k])) (e.g. a gated linear unit's
// SiLU(g) * u, F supplied by the engine). Same bits as storing the FP32 values and running x16_tiles_kernel: the FP32
// result is pinned in a register (asm) so the compiler cannot fold its last multiply into the FP16 conversion
// (v_fma_mix: one rounding instead of two). Saves the FP32 store and the tile pass's read of it.
template <class F, class Q = TileRne> __global__ __launch_bounds__(256) void x16_tiles_map2_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                                              _Float16* __restrict__ xt, unsigned rows, unsigned in) {
    const unsigned chunks = in / 8U;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * chunks) return;
    const unsigned r = static_cast<unsigned>(i / chunks), c = static_cast<unsigned>(i % chunks);
    const std::size_t at = static_cast<std::size_t>(r) * in + c * 8U;
    using F8 = float __attribute__((ext_vector_type(8)));
    using H8 = _Float16 __attribute__((ext_vector_type(8)));
    const F8 va = *reinterpret_cast<const F8*>(a + at), vb = *reinterpret_cast<const F8*>(b + at);  // two b128 loads each
    F8 v;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        float t = F::apply(va[j], vb[j]);
        asm volatile("" : "+v"(t));
        v[j] = t;
    }
    Q::apply(v);
    H8 h;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) h[j] = static_cast<_Float16>(v[j]);
    *reinterpret_cast<H8*>(xt + (static_cast<std::size_t>(c / 8U) * rows + r) * 64U + (c % 8U) * 8U) = h;
}
template <class F, class Q = TileRne> inline void enqueue_x16_tiles_map2(const float* a, const float* b, _Float16* xt, unsigned rows, unsigned in, hipStream_t s) {
    const std::size_t n = static_cast<std::size_t>(rows) * (in / 8U);
    if (n) STRIX_HIP_LAUNCH(Rdna3Layout, x16_tiles_map2_kernel<F, Q><<<dim3(static_cast<unsigned>((n + 255U) / 256U)), dim3(256), 0, s>>>(a, b, xt, rows, in));
}
// Cols mixin: Base's tile / stage hooks, A fragments from the x16 tiles, column-fast CTA order
// (launch dim3(column blocks, row blocks)).
template <class Base> struct X16Cols : Base {
    static constexpr bool kColumnFast = true;
    const _Float16* xt;
    unsigned rows;
    __device__ __forceinline__ Half16 fragment(unsigned row, unsigned unit) const {
        using GH16 = const Half16 __attribute__((address_space(1)));
        const _Float16* p = detail::uniform(xt) + (static_cast<std::size_t>(unit / 4U) * detail::uni(rows) + row) * 64U + (unit % 4U) * 16U;
        return *(GH16*)p;
    }
};
// Column width of a column-fast x16 launch: the widest of 4 / 2 / 1 tiles that divides `tiles` (no dead tiles).
inline unsigned x16_tc(unsigned tiles) { return tiles % 4U == 0 ? 4U : tiles % 2U == 0 ? 2U : 1U; }
// ---------------------------------------------------------------- one matrix, guarded (FAST products that feed a selection)
// Guarded<Store>: the same stores, plus flags[r] = 1 for a row with a non-finite sum. x is rounded to FP16 in the A
// fragments, so a finite |x| > 65504 becomes inf and every sum of that row is inf or NaN (inf * 0 = NaN): the flag is
// complete for overflow. The adapter's fallback kernel then calls exact_rows(), which recomputes the flagged rows with
// the family's exact chain and clears the flags (zeroed once at allocation, left zero by every fallback).
template <class Inner> struct Guarded {
    Inner inner;
    unsigned* flags;  // [rows]
    template <class S> struct View {
        S& s;
        unsigned* flags;
        __device__ __forceinline__ auto open(unsigned i, const ColumnTile& ct, unsigned c) const { return s.open(i, ct, c); }
        template <class T> __device__ __forceinline__ void put(const T& t, unsigned r, float v) const {
            if (!__builtin_isfinite(v)) atomicOr(flags + r, 1U);
            s.put(t, r, v);
        }
        __device__ __forceinline__ void close() const { s.close(); }
    };
    template <class F> __device__ __forceinline__ void run(F&& f) {
        inner.run([&](auto& s) __attribute__((always_inline)) {
            View<std::remove_reference_t<decltype(s)>> v{s, flags};
            f(v);
        });
    }
};

// The fallback walk, run by every thread of a CTA: CTA b covers rows [b * span, min((b + 1) * span, rows)) in steps of
// blockDim.x rows; a step lists its flagged rows in LDS (list[blockDim.x], *count), calls row(r) once per listed row
// with every thread (barrier after each) and clears their flags. Nothing flagged: one flag read per row.
template <class Row>
__device__ __forceinline__ void exact_rows(unsigned* flags, unsigned rows, unsigned span, unsigned* list, unsigned* count, Row&& row) {
    const unsigned first = blockIdx.x * span, last = first + span < rows ? first + span : rows;
    for (unsigned base = first; base < last; base += blockDim.x) {
        if (threadIdx.x == 0U) *count = 0U;
        __syncthreads();
        const unsigned r = base + threadIdx.x;
        const bool mine = r < last && flags[r] != 0U;
        if (mine) list[atomicAdd(count, 1U)] = r;
        __syncthreads();
        const unsigned n = *count;
        for (unsigned i = 0; i < n; ++i) {
            row(list[i]);
            __syncthreads();
        }
        if (mine) flags[r] = 0U;
        __syncthreads();  // every thread read *count before the next step resets it
    }
}

// Columns of one [n][in] FP16 matrix (n % 16 == 0): tile t = outputs [16 t, 16 t + 16); tiles past n / 16 are dead
// (they read tile 0). The store receives y + 16 t and stride (RawStore: y[r * stride + column]).
template <bool ColumnsFastest> struct MatrixCols {
    static constexpr bool kColumnFast = ColumnsFastest;
    const _Float16* w;
    float* y;
    unsigned in, stride, tiles, tile0;
    __device__ __forceinline__ ColumnTile tile(unsigned i) const {
        const unsigned t = tile0 + i;
        if (t < tiles) return {w + static_cast<std::size_t>(t) * 16U * in, y + t * 16U, stride, true};
        return {w, y, stride, false};
    }
};

template <unsigned TC, bool ColumnsFastest, class Store>
__global__ __launch_bounds__(256) void matrix_kernel(const float* x, unsigned rows, MatrixCols<ColumnsFastest> cols, Store store) {
    __shared__ Storage<TC> lds;
    core<TC>(x, cols.in, rows, cols, lds, store, true);
}

// Launch forms of a one-matrix product, all with the same bits (each tile's chain does not depend on the form):
//   plan   : 16-tile CTA columns, the remainder in plan()'s width (one x read per launch: two when n % 256 != 0)
//   narrow4: 4-tile CTA columns, column-fastest grid, one launch (the column blocks of a row block share x in L2)
//   wide16 : 16-tile CTA columns, column-fastest grid, one launch, dead tiles up to a multiple of 16
// STRIX_F16_MATRIX_FORM = auto (adapter's choice) | plan | narrow4 | wide16.
enum class MatrixForm : unsigned { plan = 0, narrow4 = 1, wide16 = 2 };
inline MatrixForm matrix_form(MatrixForm automatic) {
    static const int f = envcfg::choice("STRIX_F16_MATRIX_FORM", {"auto", "plan", "narrow4", "wide16"}, 0);
    return f <= 0 ? automatic : static_cast<MatrixForm>(f - 1);
}
inline const char* matrix_form_name(MatrixForm f) {
    return f == MatrixForm::narrow4 ? "narrow4" : f == MatrixForm::wide16 ? "wide16" : "plan";
}

// y-side contract as core (in % 128 == 0, rows * in * 4 < 2^32, n % 16 == 0); the caller checks.
// Narrow4Only = true: an adapter that binds only narrow4 builds no 16-tile kernel (the 16-tile CTA column keeps its WMMA
// chains at the 256-VGPR cap, in scratch on gfx1151); every requested form then runs narrow4 (same bits).
template <bool Narrow4Only = false, class Store>
inline void launch_matrix(MatrixForm form, const float* x, unsigned rows, const _Float16* w, unsigned in, unsigned n, float* y,
                          unsigned stride, const Store& store, hipStream_t s) {
    const unsigned tiles = n / 16U, gr = (rows + kRows - 1U) / kRows;
    if (Narrow4Only || form == MatrixForm::narrow4) {
        STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<4, true, Store><<<dim3((tiles + 3U) / 4U, gr), 256, 0, s>>>(x, rows, MatrixCols<true>{w, y, in, stride, tiles, 0U}, store));
        return;
    }
    if constexpr (!Narrow4Only) {
        if (form == MatrixForm::wide16) {
            STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<16, true, Store><<<dim3((tiles + 15U) / 16U, gr), 256, 0, s>>>(x, rows, MatrixCols<true>{w, y, in, stride, tiles, 0U}, store));
            return;
        }
        const Plan pl = plan(tiles, rows, true);
        if (pl.full) STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<16, false, Store><<<dim3(gr, pl.full), 256, 0, s>>>(x, rows, MatrixCols<false>{w, y, in, stride, tiles, 0U}, store));
        const MatrixCols<false> rest{w, y, in, stride, tiles, pl.full * 16U};
        switch (pl.tc) {
        case 4: STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<4, false, Store><<<dim3(gr, pl.gy), 256, 0, s>>>(x, rows, rest, store)); break;
        case 2: STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<2, false, Store><<<dim3(gr, pl.gy), 256, 0, s>>>(x, rows, rest, store)); break;
        case 1: STRIX_HIP_LAUNCH(Rdna3Layout, matrix_kernel<1, false, Store><<<dim3(gr, pl.gy), 256, 0, s>>>(x, rows, rest, store)); break;
        default: break;
        }
    }
}

}  // namespace strix::core::f16_dense_tall
