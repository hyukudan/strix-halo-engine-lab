#pragma once

#include "core/f16_tile_gemm.hpp"
#include "core/lds_barrier.hpp"
#include "core/microscaled_pretile.hpp"
#include "core/microscaled_f16_staging.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "moe_core/short_persistent_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"

#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>

namespace strix::moe_core::grouped_microscaled::register_wmma {

namespace gemm = core::f16_tile_gemm;
namespace ops = attn_core::tile;

inline constexpr unsigned kThreads = 128U;
inline constexpr unsigned kWaveThreads = 32U;
inline constexpr unsigned kSparseWorkgroupWaves = kThreads / kWaveThreads;

// Compare the workgroup and lookahead at the same grouped BF16 identity.
inline bool sparse_workgroup() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_WORKGROUP", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool sparse_device() {
    const auto& device = hip::arch::detail::current_device_caps();
    return lowprec::hip_register_decode_capability(device.arch).register_wmma;
}

inline bool sparse_scale_cache() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_SCALE_CACHE", false, EnvFlagMatch::exact);
    return enabled;
}

// An explicit STRIX_HIP_MOE_SPARSE_PRETILE wins; unset, the serve's single load-time decision
// (serve::hip_pretile_load, bound by the shared FAST default resolver) decides.
inline bool sparse_pretile() {
    static const int forced = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_SPARSE_PRETILE"));
    return forced >= 0 ? forced == 1 : ::strix::serve::hip_pretile_load::enabled();
}

inline bool sparse_early_lookahead() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_EARLY_LOOKAHEAD", false, EnvFlagMatch::exact);
    return enabled;
}

// STRIX_HIP_MOE_SHORT_DEPTH: unset or empty = auto (two stages at <= 2 rows per expert), 0 or 1 = one stage, 2 = two.
inline unsigned short_depth_switch() {
    const char* raw = envcfg::text("STRIX_HIP_MOE_SHORT_DEPTH");
    if (raw == nullptr || *raw == '\0') return short_persistent::kAutoDepth;
    const unsigned depth = envcfg::number<unsigned>("STRIX_HIP_MOE_SHORT_DEPTH", 1U, 0U, short_persistent::kMaxDepth);
    return depth == 0U ? 1U : depth;
}

// Straight-line one-stage short body (c1_h1e): the four K16 steps of a K64 stage as one block, the default (bits
// unchanged: same K16 order and WMMA operands). STRIX_HIP_MOE_SHORT_STRAIGHT=0 is the tester OFF switch. Tests may
// set short_straight_override (0 / 1) to compare both bodies in one process.
inline int short_straight_override = -1;
inline bool short_straight_switch() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SHORT_STRAIGHT", true, EnvFlagMatch::exact);
    return short_straight_override >= 0 ? short_straight_override != 0 : enabled;
}

// Occupancy of the one-stage short schedule: dynamic LDS reserved per CTA that the kernel never touches (bits
// unchanged). On gfx1151 the default 11776 B (+ 4608 B static = 16 KiB per CTA) caps a WGP (128 KiB LDS) at 8 CTAs =
// 8 waves per SIMD, the rate optimum for this body (c1_h1e, rocprofv3 r8 W13+W2: 886 us at the 16-wave cap ->
// 790-816 us; r4 586 -> 499-514 us; r1/r2 tie). Other targets default to 0 (not measured). The depth-2 body
// (different static LDS) takes no reserve. STRIX_HIP_MOE_SHORT_LDS_PAD=<bytes> overrides (0 = no cap); a value whose
// static + reserve exceeds 64 KiB is refused at launch.
inline constexpr unsigned kShortOccupancyLdsPadGfx1151 = 11776U;
inline constexpr unsigned kShortMaxLdsPerCta = 64U * 1024U;
inline unsigned short_occupancy_lds() {
    static const int forced = [] {
        const char* raw = envcfg::text("STRIX_HIP_MOE_SHORT_LDS_PAD");
        if (raw == nullptr || *raw == '\0') return -1;
        const unsigned value = envcfg::number<unsigned>("STRIX_HIP_MOE_SHORT_LDS_PAD", 0U, 0U, kShortMaxLdsPerCta);
        std::fprintf(stderr, "strix-hip-moe-short lds_pad=%u identity=unchanged\n", value);
        return static_cast<int>(value);
    }();
    if (forced >= 0) return static_cast<unsigned>(forced);
    return hip::arch::detail::current_device_caps().arch.starts_with("gfx1151") ? kShortOccupancyLdsPadGfx1151 : 0U;
}

// Persistent trait of the short schedule (default off): CTAs per CU walk the (expert tile, panel) items, and the
// predecoded schedules may keep two K64 stages in flight. Work moves between CTAs only; every output keeps one wave
// over ascending K, so the bits are those of the one-CTA-per-item grid at every setting (short_persistent_plan.hpp).
// Budget unit: this binding has always multiplied the knob by HIP's reported processor count
// (short_persistent_budget_units), which on RDNA counts WGPs: STRIX_HIP_MOE_SHORT_PERSIST=N launches N CTAs per WGP,
// N / 2 per CU (gfx1151: 20 x N). The receipt states the unit and the CU count.
inline unsigned short_persistent_budget_units(const hip::arch::ProcessorUnits& processors) noexcept {
    // Incumbent unit, kept until a device A/B qualifies processors.compute_units (twice the CTAs on RDNA).
    return processors.reported;
}
inline short_persistent::Config short_persistent_config() {
    static const short_persistent::Config config{
        envcfg::number<unsigned>("STRIX_HIP_MOE_SHORT_PERSIST", 0U, 0U, short_persistent::kMaxCtasPerCu),
        short_depth_switch()};
    return config;
}

// A zero crossover keeps production on the staged schedule until the
// workload is calibrated. The flag is the comparison arm at fixed geometry.
inline unsigned crossover() {
    static const unsigned rows = envcfg::flag("STRIX_HIP_MOE_REGISTER_WMMA", false, EnvFlagMatch::exact)
        ? envcfg::number<unsigned>("STRIX_HIP_MOE_REGISTER_MIN_ROWS", 0U, 0U, 65535U) : 0U;
    return rows >= kMinRegisterRowsPerExpert ? rows : 0U;
}

// Format traits of the predecoded short schedule. An SP3 operand (PackedOperand<sp3>::kSp3Run) keeps a compact K64 run
// (7 dwords against NVFP4's 9), so it takes the NVFP4 lookahead order, and reads its own N128 wide image.
template <class Weights>
inline constexpr bool kSp3Operand = requires { requires Weights::kSp3Run; };
template <class Weights>
inline constexpr bool kCompactRun = Weights::kNvfp4 || kSp3Operand<Weights>;

template <class Weights>
__device__ __forceinline__ auto wide_operand(const Weights& weights, const std::uint8_t* image) {
    if constexpr (kSp3Operand<Weights>) return core::microscaled_pretile::Sp3WideOperand{weights, image};
    else return core::microscaled_pretile::WideOperand{weights, image};
}

template <bool Cached, class Weights>
__device__ __forceinline__ ops::Frag weight_fragment(const Weights& weights, const typename Weights::Tile16& tile,
                                                     const core::Nvfp4Bf16ScaleCache* cache) {
    std::uint32_t words[8];
    if constexpr (Cached) core::decode_tile_bf16(weights, tile, words, cache);
    else core::decode_tile_bf16(weights, tile, words);
    return __builtin_bit_cast(ops::Frag, words);
}

// E4M3FN scale bits map directly to normal binary16 after rebiasing.
// The existing decoder handles the E4M3 subnormal and reserved bytes.
// One lane's K64 NVFP4 wide-pretile run as dwords: codes[2j], codes[2j + 1] hold logical K16 fragment j and
// scale byte j its scale code (the same mapping as Tile64::take_fragment, after the FP16 slot swap for FP16).
struct ShortWordRun {
    std::uint32_t codes[8];
    std::uint32_t scales;
};

template <class Operand>
__device__ __forceinline__ ShortWordRun load_word_run(const Operand& weights, unsigned physical_column, unsigned k) {
    const auto src = core::microscaled_pretile::wide_address(weights.image, static_cast<unsigned>(weights.matrix.columns),
                                                             static_cast<unsigned>(weights.matrix.rows), physical_column, k);
    using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
    const U4 lo = *static_cast<const U4*>(__builtin_assume_aligned(src.lo, 16));
    const U4 hi = *static_cast<const U4*>(__builtin_assume_aligned(src.hi, 16));
    ShortWordRun run;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        run.codes[i] = lo[i];
        run.codes[4U + i] = hi[i];
    }
    run.scales = *static_cast<const std::uint32_t*>(__builtin_assume_aligned(src.scales, 4));
    return run;
}

__device__ __forceinline__ core::microscaled_pretile::Nvfp4::Tile16 word_fragment(const ShortWordRun& run, unsigned j) {
    core::microscaled_pretile::Nvfp4::Tile16 tile;
    const std::uint32_t pair[2]{run.codes[2U * j], run.codes[2U * j + 1U]};
    static_assert(sizeof(tile.codes) == sizeof(pair));
    __builtin_memcpy(tile.codes, pair, sizeof(pair));
    tile.scale_code = static_cast<std::uint8_t>(run.scales >> (8U * j));
    return tile;
}

template <Arithmetic Mode>
__device__ __forceinline__ gemm::Frag fp16_weight_fragment(const core::microscaled_pretile::Nvfp4::Tile16& tile) {
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    const auto scale = __builtin_bit_cast(_Float16, fp16_nvfp4_scale_bits(tile.scale_code));
    std::uint32_t codes[2], words[8];
    __builtin_memcpy(codes, tile.codes, sizeof(codes));
    core::microscaled_f16::e2m1_pairs(codes[0], words);
    core::microscaled_f16::e2m1_pairs(codes[1], words + 4);
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i)
        words[i] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, words[i]) * Half2{scale, scale});
    return __builtin_bit_cast(gemm::Frag, words);
}

__device__ __forceinline__ gemm::U4 fp16_activation_chunk(gemm::U4 bf16) {
    gemm::U4 half;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const float lo = __builtin_bit_cast(float, bf16[i] << 16U);
        const float hi = __builtin_bit_cast(float, bf16[i] & 0xFFFF0000U);
        half[i] = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(lo, hi));
    }
    return half;
}

// These rows are 16-byte aligned, which is enough for the two vector loads.
__device__ __forceinline__ gemm::Frag direct_fragment(const gemm::U4* row, unsigned k) {
    struct Pair { gemm::U4 lo, hi; };
    if (!row) return {};
    return __builtin_bit_cast(gemm::Frag, Pair{row[k / 8U], row[k / 8U + 1U]});
}

inline constexpr unsigned kDecodeStageVectors = kRegisterDecodeStageK / 8U;
template<unsigned Rows>
using DecodeStage = gemm::U4[Rows][kDecodeStageVectors + 1U];

// One FP32 output in the N128 image's physical column order: the fused pair forms gate/up across adjacent lanes,
// plain stores map the physical column back to its logical output.
template <bool Preweighted, class Tile>
__device__ __forceinline__ void put_wide(const Tile& tile, unsigned batch, unsigned row, unsigned column, float value,
                                         bool interleaved_gate_up) {
    if constexpr (requires { tile.pair; }) {
        tile.pair.template put_interleaved<Preweighted>(row, column, value);
    } else if constexpr (requires { tile.store.put_adjacent(batch, row, column, value); }) {
        tile.store.put_adjacent(batch, row, column, value);
    } else {
        tile.store.put(batch, row,
                       core::microscaled_pretile::wide_logical_column(column, tile.shape.N, interleaved_gate_up), value);
    }
}

// Both LDS schedules broadcast K64 A to four waves. Each wave computes
// two N16 fragments, reusing decoded B across the two M16 accumulators where
// present. The short W13 schedule keeps adjacent gate/up columns in one
// fragment, while the incumbent pairs corresponding columns across fragments.
template <unsigned RowTiles, unsigned SparseWaves, bool Cached, bool Pretiled, bool Early,
          bool Interleaved, bool SharedA, unsigned StageRows = Interleaved ? 16U : kWavePanelRows, Arithmetic Mode = Arithmetic::bf16,
          unsigned Depth = 1U, bool Straight = false, class Tile>
__device__ __forceinline__ void project_decode(const Tile& tile, unsigned batch, unsigned first_row,
                                               unsigned lane, unsigned wave, unsigned panel,
                                               std::type_identity_t<DecodeStage<StageRows>>* stages,
                                               const core::Nvfp4Bf16ScaleCache* cache,
                                               const std::uint8_t* image = nullptr, bool interleaved_gate_up = false) {
    constexpr bool Fp16 = is_fp16(Mode);
    const auto weights = [&] {
        if constexpr (Interleaved && Pretiled) {
            return wide_operand(tile.weights, image);
        } else if constexpr (Pretiled) {
            static_assert(decltype(tile.weights)::kNvfp4);
            return core::microscaled_pretile::Operand<requires { tile.pair; }>{tile.weights, image};
        } else {
            return tile.weights;
        }
    }();
    static_assert(decltype(tile.weights)::kStageColumns == kRegisterDecodeStageK);
    constexpr bool paired = requires { tile.pair; };
    constexpr bool sparse = SparseWaves != 0U;
    constexpr bool sparse_workgroup = SparseWaves == kSparseWorkgroupWaves;
    static_assert(!sparse || RowTiles == 1U);
    static_assert(!Fp16 || (Interleaved && Pretiled && SharedA && Early && !Cached));
    static_assert(kSparseDecodeRows <= 16U);
    static_assert(RowTiles * 16U <= StageRows);
    constexpr unsigned columns = sparse ? SparseWaves * kWaveThreads : gemm::kBN;
    const unsigned column = panel * (!Interleaved && paired ? columns / 2U : columns) +
                            wave * (!Interleaved && paired ? 16U : 32U) + (lane & 15U);
    const unsigned second = column + (!Interleaved && paired ? tile.shape.N / 2U : 16U);
    const auto& shape = tile.shape;
    // Wide descriptors may end in a partial M16 or have fewer fragments
    // than the CTA can carry. The live extent is uniform across the CTA.
    constexpr bool partial_panel = Interleaved && RowTiles > 1U;
    const unsigned live_tiles = partial_panel ? (shape.rows - first_row + 15U) / 16U : RowTiles;
    const unsigned loader_row = SharedA ? threadIdx.x / kDecodeStageVectors : lane & 15U;
    const unsigned loader_vector = SharedA ? threadIdx.x % kDecodeStageVectors : 0U;
    const gemm::U4* input[RowTiles]{};
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m) {
        auto row = first_row + 16U * m + loader_row;
        if (row < shape.rows) {
            if constexpr (requires { tile.rows; }) row = tile.rows(row);
            input[m] = reinterpret_cast<const gemm::U4*>(shape.a16 + std::size_t{row} * shape.a_row) + loader_vector;
        }
    }

    constexpr bool compact = kCompactRun<decltype(tile.weights)>;
    static_assert(!kSp3Operand<decltype(tile.weights)> || (Interleaved && Pretiled && Early && !Fp16 && !Cached));
    constexpr bool predecode = Interleaved ? Early && compact : (Pretiled || Early);
    constexpr bool lookahead = (Interleaved ? predecode : sparse_workgroup || predecode) && compact;
    const bool upper = lane >= 16U;
    const unsigned physical_column = upper ? second : column;
    const unsigned weight_column = Interleaved && !Pretiled
        ? core::microscaled_pretile::wide_logical_column(physical_column, shape.N, paired || interleaved_gate_up)
        : physical_column;
    static_assert(Depth == 1U || (Depth == 2U && predecode && Interleaved && Pretiled && SharedA && RowTiles == 1U));
    ops::Acc acc0[RowTiles]{}, acc1[RowTiles]{};
    if constexpr (Depth > 1U) {
        // Depth 2 (c1_h1d): two K64 weight runs in flight per lane in two dword buffers used in turn (stage
        // loop unrolled by two: no register copy of an in-flight run), and the next stage's A chunk issued
        // before the weight refill, so waiting for A never drains the weights. Each output keeps one wave,
        // ascending K and the K16 order of the depth-1 body: bits unchanged. The byte-array form carried the
        // run as one VGPR per code byte (ISA: 134 VGPRs, 10 waves/SIMD, waits right after issue).
        const unsigned stages_k = shape.K;
        // The short path K is a positive multiple of the K64 stage (last_k and the clamps rely on it).
        __builtin_assume(stages_k >= kRegisterDecodeStageK && stages_k % kRegisterDecodeStageK == 0U);
        // Global address space: a flat load also counts in lgkmcnt, so every LDS wait drained it (and the
        // weights behind it in vmcnt order).
        using GlobalU4 = const __attribute__((address_space(1))) gemm::U4;
        // Every load below is issued unconditionally (clamped to a valid row / last stage, value masked):
        // a conditional load left the wait counter pass with vmcnt(0) at the stage boundary.
        const bool a_live = input[0] != nullptr;
        const auto a_row = (GlobalU4*)(a_live ? input[0] : [&] {
            auto row = first_row;
            if constexpr (requires { tile.rows; }) row = tile.rows(row);
            return reinterpret_cast<const gemm::U4*>(shape.a16 + std::size_t{row} * shape.a_row) + loader_vector;
        }());
        const unsigned last_k = stages_k - kRegisterDecodeStageK;
        const auto a_chunk = [&](unsigned k) {
            const gemm::U4 chunk = a_row[(k < stages_k ? k : last_k) / 8U];
            return a_live && k < stages_k ? chunk : gemm::U4{};
        };
        const auto refill = [&](unsigned k) { return load_word_run(weights, weight_column, k < stages_k ? k : last_k); };
        // Converted at the LDS store, not at the load: converting right after issue waited for it.
        const auto a_stage = [](gemm::U4 chunk) {
            if constexpr (Fp16) chunk = fp16_activation_chunk(chunk);
            return chunk;
        };
        ShortWordRun buffer[2];
        buffer[0] = load_word_run(weights, weight_column, 0U);
        auto a_next = a_chunk(0U);
        buffer[1] = refill(kRegisterDecodeStageK);
        const auto stage = [&](unsigned stage_k, ShortWordRun& run) {
            const unsigned half_stage = (stage_k / kRegisterDecodeStageK) & 1U;
            if (0U < live_tiles) stages[half_stage][loader_row][loader_vector] = a_stage(a_next);
            // LDS-only publish: __syncthreads() waits vmcnt(0) and drained both in-flight weight runs.
            core::lds_barrier();
            a_next = a_chunk(stage_k + kRegisterDecodeStageK);
            const ShortWordRun current = run;
            run = refill(stage_k + 2U * kRegisterDecodeStageK);
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const unsigned k = 16U * (Fp16 ? pretile_fp16_k16(i) : i);
                const auto fragment = word_fragment(current, k / 16U);
                const auto mine = [&] {
                    if constexpr (Fp16) return fp16_weight_fragment<Mode>(fragment);
                    else return __builtin_bit_cast(gemm::Frag, weight_fragment<Cached>(weights, fragment, cache));
                }();
                gemm::Frag peer;
#pragma unroll
                for (unsigned v = 0; v < 8U; ++v)
                    peer[v] = STRIX_HIP_EXCHANGE16(mine[v], mine[v], false, false);
                const auto weight0 = __builtin_bit_cast(ops::Frag, upper ? peer : mine);
                const auto weight1 = __builtin_bit_cast(ops::Frag, upper ? mine : peer);
                if (0U < live_tiles) {
                    const auto a = gemm::detail::fragment(reinterpret_cast<const std::uint32_t*>(
                        &stages[half_stage][lane & 15U][k / 8U]));
                    const auto activation = __builtin_bit_cast(ops::Frag, a);
                    constexpr auto operand = Fp16 ? ops::Operand::f16 : ops::Operand::bf16;
                    acc0[0] = ops::mma<operand>(activation, weight0, acc0[0]);
                    acc1[0] = ops::mma<operand>(activation, weight1, acc1[0]);
                }
            }
        };
        for (unsigned stage_k = 0U; stage_k < stages_k; stage_k += 2U * kRegisterDecodeStageK) {
            stage(stage_k, buffer[0]);
            if (stage_k + kRegisterDecodeStageK < stages_k) stage(stage_k + kRegisterDecodeStageK, buffer[1]);
        }
    }
    if constexpr (Depth == 1U) {
        auto ready = weights.load_tile64(weight_column, 0U);
        for (unsigned stage_k = 0U; stage_k < shape.K; stage_k += kRegisterDecodeStageK) {
            auto current = ready;
            if constexpr (Fp16) {
                // take_fragment advances the register window in physical order.
                // Swap its middle code packets and take their scales by logical K16.
                const auto second_codes = current.codes.second;
                current.codes.second = current.codes.third;
                current.codes.third = second_codes;
            }
            // The publish barrier also retires readers of the other half. The
            // next iteration writes that half while this one is still in use.
            const unsigned half_stage = (stage_k / kRegisterDecodeStageK) & 1U;
            if constexpr (SharedA) {
                auto& stage = stages[half_stage];
#pragma unroll
                for (unsigned m = 0; m < RowTiles; ++m) {
                    if (m >= live_tiles) continue;
                    auto chunk = input[m] ? input[m][stage_k / 8U] : gemm::U4{};
                    if constexpr (Fp16) chunk = fp16_activation_chunk(chunk);
                    stage[16U * m + loader_row][loader_vector] = chunk;
                }
                __syncthreads();
            }

            const auto step = [&](unsigned k, bool prefetch) {
                // The instruction expects both halves of a wave to carry the
                // same B. Generate one column on each half, then swap to form
                // the two replicated fragments without a duplicate decode.
                // Issue the A load before the next B tile so waiting for A at
                // the current WMMA need not drain the new B reads.
                gemm::Frag prefetched_a;
                if constexpr (lookahead && !SharedA) prefetched_a = direct_fragment(input[0], stage_k + k);
                // Start the next run before the first decode in the early
                // schedule. Its shorter live range can also help the row image.
                if constexpr (predecode) {
                    if (prefetch && stage_k + kRegisterDecodeStageK < shape.K)
                        ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
                }
                const auto fragment = current.take_fragment(k / 16U);
                const auto mine = [&] {
                    if constexpr (Fp16) return fp16_weight_fragment<Mode>(fragment);
                    else return __builtin_bit_cast(gemm::Frag, weight_fragment<Cached>(weights, fragment, cache));
                }();
                // Issue the next packed run while the current stage still has
                // lane exchange and WMMA work to retire.
                if constexpr ((!Interleaved || Early) && !predecode) {
                    if (prefetch && stage_k + kRegisterDecodeStageK < shape.K)
                        ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
                }
                gemm::Frag peer;
#pragma unroll
                for (unsigned i = 0; i < 8U; ++i)
                    peer[i] = STRIX_HIP_EXCHANGE16(mine[i], mine[i], false, false);
                const auto weight0 = __builtin_bit_cast(ops::Frag, upper ? peer : mine);
                const auto weight1 = __builtin_bit_cast(ops::Frag, upper ? mine : peer);
#pragma unroll
                for (unsigned m = 0; m < RowTiles; ++m) {
                    if (m >= live_tiles) continue;
                    gemm::Frag a;
                    if constexpr (lookahead && !SharedA) a = prefetched_a;
                    else if constexpr (!SharedA) a = direct_fragment(input[m], stage_k + k);
                    else a = gemm::detail::fragment(reinterpret_cast<const std::uint32_t*>(
                        &stages[half_stage][16U * m + (lane & 15U)][k / 8U]));
                    const auto activation = __builtin_bit_cast(ops::Frag, a);
                    constexpr auto operand = Fp16 ? ops::Operand::f16 : ops::Operand::bf16;
                    acc0[m] = ops::mma<operand>(activation, weight0, acc0[m]);
                    acc1[m] = ops::mma<operand>(activation, weight1, acc1[m]);
                }
            };
            if constexpr (Fp16 && Straight) {
                // Straight-line policy: the four K16 steps of a stage as one block (no 3-trip loop with its
                // per-trip branch and register rotation); same K16 order, same bits.
                step(0U, true);
#pragma unroll
                for (unsigned i = 1U; i < 4U; ++i) step(16U * pretile_fp16_k16(i), false);
            } else if constexpr (Fp16) {
                step(0U, true);
#pragma unroll 1
                for (unsigned i = 1U; i < 4U; ++i) step(16U * pretile_fp16_k16(i), false);
            } else if constexpr (Interleaved && !Early) {
#pragma unroll 1
                for (unsigned k = 0U; k < kRegisterDecodeStageK; k += 16U) step(k, false);
                if (stage_k + kRegisterDecodeStageK < shape.K)
                    ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
            } else if constexpr (lookahead && Straight) {
                step(0U, true);
#pragma unroll
                for (unsigned k = 16U; k < kRegisterDecodeStageK; k += 16U) step(k, false);
            } else if constexpr (lookahead) {
                // NVFP4 has half the code VGPRs of MXFP8 per K64. Only NVFP4
                // keeps the next K64 run live for most of the current stage.
                step(0U, true);
#pragma unroll 1
                for (unsigned k = 16U; k < kRegisterDecodeStageK; k += 16U) step(k, false);
            } else {
#pragma unroll 1
                for (unsigned k = 0U; k < kRegisterDecodeStageK - 16U; k += 16U) step(k, false);
                step(kRegisterDecodeStageK - 16U, true);
            }
        }
    }

    // The sparse admission caps the source rows of every expert panel.
    // Leave the upper accumulators to WMMA and omit their dead store code.
    constexpr unsigned stores_per_lane = sparse_workgroup ? (kSparseDecodeRows + 1U) / 2U : 8U;
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m)
        for (unsigned i = 0; i < stores_per_lane; ++i) {
            const unsigned row = first_row + 16U * m + 2U * i + (lane >> 4U);
            if (row >= shape.rows) continue;
            const float scale = Fp16 ? tile.weights.matrix.outer_scale : 1.0F;
            const float first_value = Fp16 ? acc0[m][i] * scale : acc0[m][i];
            const float second_value = Fp16 ? acc1[m][i] * scale : acc1[m][i];
            if constexpr (Interleaved) {
                put_wide<folds_router_weight(Mode)>(tile, batch, row, column, first_value, interleaved_gate_up);
                put_wide<folds_router_weight(Mode)>(tile, batch, row, second, second_value, interleaved_gate_up);
            } else if constexpr (paired) {
                tile.pair.put(row, column, acc0[m][i], acc1[m][i]);
            } else {
                tile.store.put(batch, row, column, acc0[m][i]);
                tile.store.put(batch, row, second, acc1[m][i]);
            }
        }
}

template<unsigned Rows>
using M128Stage = gemm::U4[Rows][WideM128Layout<128U>::kRowVectors];
struct FragHalves { gemm::U4 lo, hi; };

// Schedule::pretile_m128 (WideM128Layout): one 8-wave CTA per 128-row descriptor and column panel. Per K32 step all
// threads stage the A rows and decode every (column, K16) weight tile of the panel once, with the same
// weight_fragment words as pretile_m64, into a [column][K32] stage; after the publish barrier each wave reads its
// A and B fragments straight from LDS (no lane exchange) and a second barrier retires them. The K16 chain of every
// output is ascending from +0 as in pretile_m64, and a 16x16x16 WMMA tile depends only on its own A row, B column
// and accumulator, so the bits equal pretile_m64's for any wave layout.
// Fp16 (TURBO, STRIX_HIP_PREFILL_MOE_WIDE): the FP16 pretile trait's operands on the same stages (activations
// converted at the stage, weights by fp16_weight_fragment, the outer scale at the store); the K16 chain stays
// ascending, so its bits differ from the M64 FP16 body's 0,2,1,3 order.
template <unsigned PanelColumns, Arithmetic Mode = Arithmetic::bf16, class Tile>
__device__ __forceinline__ void project_m128(const Tile& tile, unsigned batch, unsigned lane, unsigned wave,
                                             unsigned panel, M128Stage<WideM128Layout<PanelColumns>::kRows>& a_stage,
                                             M128Stage<PanelColumns>& b_stage, const std::uint8_t* image,
                                             bool interleaved_gate_up) {
    using Layout = WideM128Layout<PanelColumns>;
    constexpr bool Fp16 = is_fp16(Mode);
    static_assert(decltype(tile.weights)::kNvfp4);
    const core::microscaled_pretile::WideOperand weights{tile.weights, image};
    const auto& shape = tile.shape;
    const unsigned thread = threadIdx.x;

    const gemm::U4* input[Layout::kLoads]{};
#pragma unroll
    for (unsigned load = 0U; load < Layout::kLoads; ++load) {
        auto row = Layout::load_row(thread, load);
        if (row < shape.rows) {
            if constexpr (requires { tile.rows; }) row = tile.rows(row);
            input[load] = reinterpret_cast<const gemm::U4*>(shape.a16 + std::size_t{row} * shape.a_row) +
                          Layout::load_vector(thread, load);
        }
    }
    unsigned decode_column[Layout::kDecodes], decode_k16[Layout::kDecodes];
#pragma unroll
    for (unsigned decode = 0U; decode < Layout::kDecodes; ++decode) {
        decode_column[decode] = Layout::decode_column(thread, decode);
        decode_k16[decode] = Layout::decode_k16(thread, decode);
    }

    // The next step's global loads, issued after the publish barrier so they fly under the WMMA phase.
    gemm::U4 a_next[Layout::kLoads];
    core::microscaled_pretile::Nvfp4::Tile16 b_next[Layout::kDecodes];
    const auto fetch = [&](unsigned k) {
#pragma unroll
        for (unsigned load = 0U; load < Layout::kLoads; ++load)
            a_next[load] = input[load] ? input[load][k / 8U] : gemm::U4{};
#pragma unroll
        for (unsigned decode = 0U; decode < Layout::kDecodes; ++decode)
            b_next[decode] = weights.load_tile16(panel * PanelColumns + decode_column[decode],
                                                 k + 16U * decode_k16[decode]);
    };

    const unsigned row0 = Layout::wave_row(wave);
    const unsigned column0 = Layout::wave_column(wave);
    const unsigned live = Layout::live_row_tiles(shape.rows, wave);
    ops::Acc acc[Layout::kRowTiles][Layout::kColumnTiles]{};
    fetch(0U);
    for (unsigned k = 0U; k < shape.K; k += Layout::kStageK) {
#pragma unroll
        for (unsigned load = 0U; load < Layout::kLoads; ++load)
            a_stage[Layout::load_row(thread, load)][Layout::load_vector(thread, load)] =
                Fp16 ? fp16_activation_chunk(a_next[load]) : a_next[load];
#pragma unroll
        for (unsigned decode = 0U; decode < Layout::kDecodes; ++decode) {
            const auto words = [&] {
                if constexpr (Fp16) return __builtin_bit_cast(FragHalves, fp16_weight_fragment<Mode>(b_next[decode]));
                else return __builtin_bit_cast(FragHalves, weight_fragment<false>(weights, b_next[decode], nullptr));
            }();
            b_stage[decode_column[decode]][2U * decode_k16[decode]] = words.lo;
            b_stage[decode_column[decode]][2U * decode_k16[decode] + 1U] = words.hi;
        }
        __syncthreads();
        if (k + Layout::kStageK < shape.K) fetch(k + Layout::kStageK);
        if (live != 0U) {
#pragma unroll
            for (unsigned k16 = 0U; k16 < Layout::kStageK / 16U; ++k16) {
                ops::Frag activation[Layout::kRowTiles];
#pragma unroll
                for (unsigned m = 0U; m < Layout::kRowTiles; ++m)
                    if (m < live)
                        activation[m] = __builtin_bit_cast(ops::Frag, gemm::detail::fragment(
                            reinterpret_cast<const std::uint32_t*>(&a_stage[row0 + 16U * m + (lane & 15U)][2U * k16])));
#pragma unroll
                for (unsigned n = 0U; n < Layout::kColumnTiles; ++n) {
                    const auto weight = __builtin_bit_cast(ops::Frag, gemm::detail::fragment(
                        reinterpret_cast<const std::uint32_t*>(&b_stage[column0 + 16U * n + (lane & 15U)][2U * k16])));
#pragma unroll
                    for (unsigned m = 0U; m < Layout::kRowTiles; ++m)
                        if (m < live)
                            acc[m][n] = ops::mma<Fp16 ? ops::Operand::f16 : ops::Operand::bf16>(activation[m], weight,
                                                                                             acc[m][n]);
                }
            }
        }
        __syncthreads();
    }

    const float scale = Fp16 ? tile.weights.matrix.outer_scale : 1.0F;
#pragma unroll
    for (unsigned m = 0U; m < Layout::kRowTiles; ++m) {
        if (m >= live) continue;
        for (unsigned i = 0U; i < 8U; ++i) {
            const unsigned row = row0 + 16U * m + 2U * i + (lane >> 4U);
            if (row >= shape.rows) continue;
#pragma unroll
            for (unsigned n = 0U; n < Layout::kColumnTiles; ++n)
                put_wide<folds_router_weight(Mode)>(tile, batch, row, panel * PanelColumns + column0 + 16U * n + (lane & 15U),
                               Fp16 ? acc[m][n][i] * scale : acc[m][n][i], interleaved_gate_up);
        }
    }
}

template <class Binding>
using KernelWeights = decltype(Binding::Tile::weights);  // unevaluated: no host std::declval in device code

template <bool Pretiled, class Args, class Weights = void>
__device__ __forceinline__ const std::uint8_t* pretile_image(const Args& descriptors, unsigned batch) {
    if constexpr (!Pretiled) {
        return nullptr;
    } else if constexpr (kSp3Operand<Weights>) {
        return descriptors.nvfp4_pretile + descriptors.descriptor_experts[batch] *
            (std::size_t{descriptors.inputs} / core::microscaled_pretile::kInputs * descriptors.outputs *
             core::microscaled_pretile::kSp3LaneBytes);
    } else {
        return descriptors.nvfp4_pretile + descriptors.descriptor_experts[batch] *
            (std::size_t{descriptors.inputs} / core::microscaled_pretile::kInputs *
             (descriptors.outputs / core::microscaled_pretile::kColumns) * core::microscaled_pretile::kPanelBytes);
    }
}

template <class Binding, unsigned SparseWaves = 0U, bool Cached = SparseWaves == 0U, bool Pretiled = false,
          bool Early = false, bool Short = false, bool SharedA = SparseWaves == 0U, unsigned PanelRows = 0U, Arithmetic Mode = Arithmetic::bf16,
          unsigned PanelColumns = core::microscaled_pretile::kWideColumns, bool Persistent = false, unsigned Depth = 1U,
          bool Straight = false>
__global__ __launch_bounds__(SparseWaves != 0U ? SparseWaves * kWaveThreads
                            : PanelRows == 128U ? WideM128Layout<PanelColumns>::kThreads : kThreads,
                            Short ? 6 : PanelRows != 0U ? 2 : 1)
// Depth 2 keeps the short body's full occupancy (16 waves/SIMD = <= 96 VGPRs); depth 1 is unchanged.
__attribute__((amdgpu_waves_per_eu(Depth > 1U ? 16U : 1U)))
void kernel(typename Binding::Args descriptors) {
    constexpr unsigned wide_columns = PanelRows == 128U ? PanelColumns : core::microscaled_pretile::kWideColumns;
    constexpr bool linear_grid = Short || PanelRows != 0U;
    const unsigned n_tiles = linear_grid ? descriptors.outputs / wide_columns : 1U;
    const unsigned batch = linear_grid ? blockIdx.x / n_tiles : blockIdx.z;
    const unsigned panel = linear_grid ? blockIdx.x % n_tiles : blockIdx.x;
    if constexpr (Persistent) {
        // Items in the incumbent grid's expert-major order; CTA c takes c, c + width, ... (short_persistent_plan.hpp).
        static_assert(Short && SharedA && SparseWaves == kSparseWorkgroupWaves && PanelRows == 0U && !Cached);
        static_assert(!requires { Binding::template finish<SparseWaves * kWaveThreads>(descriptors); },
                      "a per-CTA finish counts the CTAs of the one-CTA-per-item grid");
        const unsigned items = short_persistent::live_items(
            descriptors.tile_count ? *descriptors.tile_count : descriptors.count, descriptors.count, n_tiles);
        const unsigned width = short_persistent::balanced_width(items, gridDim.x);
        if (blockIdx.x >= width) return;
        const unsigned lane = threadIdx.x & 31U;
        const unsigned wave = threadIdx.x >> 5U;
        __shared__ DecodeStage<16U> stages[2];
        for (unsigned item = blockIdx.x; item < items; item += width) {
            const unsigned tile_index = item / n_tiles;
            if (!Binding::active(descriptors, tile_index)) return;  // the failure flag is uniform over the launch
            const auto tile = Binding::bind(descriptors, tile_index);
            project_decode<1U, SparseWaves, false, Pretiled, Early, Short, SharedA, 16U, Mode, Depth, Straight>(
                tile, tile_index, 0U, lane, wave, item % n_tiles, stages, nullptr,
                pretile_image<Pretiled, typename Binding::Args, KernelWeights<Binding>>(descriptors, tile_index), descriptors.pair_rows != nullptr);
            // The next item writes stage half 0 again: retire this item's readers first.
            __syncthreads();
        }
        return;
    }
    if (!Binding::active(descriptors, batch)) return;
    const auto tile = Binding::bind(descriptors, batch);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = SparseWaves == 1U ? 0U : threadIdx.x >> 5U;
    const core::Nvfp4Bf16ScaleCache* cache = nullptr;
    if constexpr (Cached && decltype(tile.weights)::kNvfp4) {
        if constexpr (SparseWaves != 0U) {
            cache = descriptors.nvfp4_scales + descriptors.descriptor_experts[batch];
        } else if (descriptors.nvfp4_scales) {
            cache = descriptors.nvfp4_scales + descriptors.descriptor_experts[batch];
        }
    }
    const std::uint8_t* image = pretile_image<Pretiled, typename Binding::Args, KernelWeights<Binding>>(descriptors, batch);
    if constexpr (PanelRows == 128U) {
        static_assert(Pretiled && SparseWaves == 0U);
        __shared__ M128Stage<WideM128Layout<PanelColumns>::kRows> a_stage;
        __shared__ M128Stage<PanelColumns> b_stage;
        static_assert(sizeof(a_stage) + sizeof(b_stage) == WideM128Layout<PanelColumns>::kLdsBytes);
        const auto uniform_wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(wave)));
        project_m128<PanelColumns, Mode>(tile, batch, lane, uniform_wave, panel, a_stage, b_stage, image,
                                   descriptors.pair_rows != nullptr);
    } else if constexpr (PanelRows != 0U) {
        __shared__ DecodeStage<PanelRows> stages[2];
        project_decode<PanelRows / 16U, 0U, false, true, true, true, true, PanelRows, Mode>(
            tile, batch, 0U, lane, wave, panel, stages, nullptr, image, descriptors.pair_rows != nullptr);
    } else if constexpr (SparseWaves != 0U) {
        if constexpr (Short && SharedA) {
            __shared__ DecodeStage<16U> stages[2];
            project_decode<1U, SparseWaves, Cached, Pretiled, Early, Short, SharedA, 16U, Mode, Depth, Straight>(
                tile, batch, 0U, lane, wave, panel, stages, cache, image, descriptors.pair_rows != nullptr);
        } else {
            project_decode<1U, SparseWaves, Cached, Pretiled, Early, Short, SharedA>(
                tile, batch, 0U, lane, wave, panel, nullptr, cache, image, descriptors.pair_rows != nullptr);
        }
        if constexpr (requires { Binding::template finish<SparseWaves * kWaveThreads>(descriptors); })
            Binding::template finish<SparseWaves * kWaveThreads>(descriptors);
    } else {
        __shared__ DecodeStage<kWavePanelRows> stages[2];
        for (unsigned first = 0U; first < tile.shape.rows; first += kWavePanelRows) {
            if (wave_row_tiles(tile.shape.rows, first / kWavePanelRows) == 2U)
                project_decode<2U, 0U, Cached, false, false, false, true>(tile, batch, first, lane, wave, panel, stages, cache);
            else
                project_decode<1U, 0U, Cached, false, false, false, true>(tile, batch, first, lane, wave, panel, stages, cache);
            // Both panel forms start by writing half zero. With an odd number
            // of K64 stages it is the half still being read by other waves.
            if (first + kWavePanelRows < tile.shape.rows && (tile.shape.K / kRegisterDecodeStageK) % 2U != 0U)
                __syncthreads();
        }
    }
}

// One worker handles every live panel for its expert and column slice.
template <class Binding, unsigned SparseWaves = 0U, bool Cached = SparseWaves == 0U, bool Pretiled = false,
          bool Early = false, bool Short = false, bool SharedA = SparseWaves == 0U, unsigned PanelRows = 0U, Arithmetic Mode = Arithmetic::bf16,
          unsigned PanelColumns = core::microscaled_pretile::kWideColumns, bool Persistent = false, unsigned Depth = 1U,
          bool Straight = false>
inline hipError_t launch_decode(const typename Binding::Args& args, hipStream_t stream, unsigned persistent_width = 0U) {
    constexpr unsigned columns = SparseWaves != 0U ? SparseWaves * kWaveThreads
                                 : PanelRows == 128U ? PanelColumns : gemm::kBN;
    constexpr unsigned threads = SparseWaves != 0U ? SparseWaves * kWaveThreads
                                 : PanelRows == 128U ? WideM128Layout<PanelColumns>::kThreads : kThreads;
    if (Persistent && persistent_width == 0U) return hipErrorInvalidValue;
    const dim3 grid = Persistent ? dim3(persistent_width)
                      : Short || PanelRows != 0U ? dim3((args.outputs / columns) * args.count)
                                                 : dim3(args.outputs / columns, 1U, args.count);
    unsigned lds_reserve = 0U;
    if constexpr (Short && Pretiled && !Persistent && Depth == 1U && SparseWaves != 0U && SharedA) {
        lds_reserve = short_occupancy_lds();
        constexpr unsigned static_lds = 2U * sizeof(DecodeStage<16U>);
        if (lds_reserve > kShortMaxLdsPerCta - static_lds) {
            std::fprintf(stderr, "strix-hip-moe-short lds_pad=%u refused: %u B static + reserve exceeds 64 KiB per CTA\n",
                         lds_reserve, static_lds);
            return hipErrorInvalidValue;
        }
    }
    STRIX_HIP_LAUNCH(Rdna3Layout,
        kernel<Binding, SparseWaves, Cached, Pretiled, Early, Short, SharedA, PanelRows, Mode, PanelColumns, Persistent,
               Depth, Straight>
            <<<grid, threads, lds_reserve, stream>>>(args));
    return hipGetLastError();
}

template <class Binding, Arithmetic Mode>
inline hipError_t launch_wide_pretile_mode(const typename Binding::Args& args, hipStream_t stream) {
    const unsigned panels = args.outputs / core::microscaled_pretile::kWideColumns;
    if (panels == 0U || args.count > std::numeric_limits<unsigned>::max() / panels)
        return hipErrorInvalidValue;
    if (args.max_tile_rows <= 16U)
        return launch_decode<Binding, 0U, false, true, true, false, true, 16U, Mode>(args, stream);
    if (args.schedule == Schedule::pretile_m32)
        return launch_decode<Binding, 0U, false, true, true, false, true, 32U, Mode>(args, stream);
    if (args.schedule == Schedule::pretile_m128) {
        // Plain (unfused, not gate/up interleaved) programs stage A once per 256 columns: 2 x 4 waves of M64 x N64.
        // FP16 modes: the TURBO wide tile (hip_prefill_wide_tile.hpp) on the same layouts.
        constexpr bool fused = requires { std::declval<typename Binding::Tile>().pair; };
        if constexpr (!fused)
            if (args.pair_rows == nullptr && args.outputs % 256U == 0U)
                return launch_decode<Binding, 0U, false, true, true, false, true, 128U, Mode, 256U>(args, stream);
        return launch_decode<Binding, 0U, false, true, true, false, true, 128U, Mode>(args, stream);
    }
    return launch_decode<Binding, 0U, false, true, true, false, true, 64U, Mode>(args, stream);
}

template <class Binding>
inline hipError_t launch_wide_pretile(const typename Binding::Args& args, hipStream_t stream) {
    switch (args.arithmetic) {
    case Arithmetic::pretile_fp16:
        return launch_wide_pretile_mode<Binding, Arithmetic::pretile_fp16>(args, stream);
    case Arithmetic::pretile_fp16_post_down:
        return launch_wide_pretile_mode<Binding, Arithmetic::pretile_fp16_post_down>(args, stream);
    default:
        return launch_wide_pretile_mode<Binding, Arithmetic::bf16>(args, stream);
    }
}

// The predecoded short schedules (NVFP4 pretile, BF16 or FP16 arithmetic) under the persistent trait / stage depth.
template <class Binding, Arithmetic Mode>
inline hipError_t launch_short_pretile(const typename Binding::Args& args, hipStream_t stream, unsigned width,
                                       unsigned depth, bool straight) {
    constexpr unsigned waves = kSparseWorkgroupWaves;
    constexpr unsigned columns = core::microscaled_pretile::kWideColumns;
    // Depth 2 assumes K is a positive multiple of the K64 stage (project_decode's clamped tail loads).
    if (depth == 2U && (args.inputs < kRegisterDecodeStageK || args.inputs % kRegisterDecodeStageK != 0U))
        return hipErrorInvalidValue;
    // A per-panel finish counts one CTA per (tile, panel): launch_short never asks it for the persistent grid.
    // Host side: a binding with a device finish declares kPanelFinish (a host requires-expression cannot see the call).
    constexpr bool has_finish = requires { Binding::kPanelFinish; } ||
                                requires { Binding::template finish<waves * kWaveThreads>(args); };
    if (width != 0U) {
        if constexpr (has_finish) {
            return hipErrorInvalidValue;
        } else {
            if (depth == 2U)
                return launch_decode<Binding, waves, false, true, true, true, true, 0U, Mode, columns, true, 2U>(args, stream, width);
            return launch_decode<Binding, waves, false, true, true, true, true, 0U, Mode, columns, true, 1U>(args, stream, width);
        }
    }
    if (depth == 2U)
        return launch_decode<Binding, waves, false, true, true, true, true, 0U, Mode, columns, false, 2U>(args, stream);
    if (straight) {
        // Receipt where the straight body is actually taken (the persistent and depth-2 bodies ignore the switch).
        static const bool receipt = (std::fprintf(stderr, "strix-hip-moe-short straight=1 body=one-stage identity=unchanged\n"), true);
        (void)receipt;
        return launch_decode<Binding, waves, false, true, true, true, true, 0U, Mode, columns, false, 1U, true>(args, stream);
    }
    return launch_decode<Binding, waves, false, true, true, true, true, 0U, Mode>(args, stream);
}

template <class Binding>
inline hipError_t launch_short(const typename Binding::Args& args, hipStream_t stream) {
    constexpr bool nvfp4 = decltype(std::declval<typename Binding::Tile>().weights)::kNvfp4;
    constexpr unsigned waves = kSparseWorkgroupWaves;
    const unsigned panels = args.outputs / core::microscaled_pretile::kWideColumns;
    if (panels == 0U || args.count > std::numeric_limits<unsigned>::max() / panels)
        return hipErrorInvalidValue;
    if constexpr (nvfp4) {
        if (is_fp16(args.arithmetic) || args.nvfp4_pretile) {
            const auto config = short_persistent_config();
            constexpr bool has_finish = requires { Binding::kPanelFinish; } ||
                                        requires { Binding::template finish<waves * kWaveThreads>(args); };
            const auto& processors = hip::arch::detail::current_device_caps().processors;
            const unsigned width = has_finish || !config.persistent() ? 0U
                : short_persistent::launch_width(panels * args.count, short_persistent_budget_units(processors),
                                                 config.ctas_per_cu);
            static const bool receipt = [&] {
                if (config.persistent() || config.depth != 1U) {
                    const auto unit = hip::arch::reported_unit_name(processors);
                    std::fprintf(stderr, "strix-hip-moe-short persist_per_unit=%u depth=%u (0 auto: 2 at <= %u rows) "
                                 "units=%u unit=%.*s compute_units=%u finish_refused=%d identity=unchanged\n",
                                 config.ctas_per_cu, config.depth, short_persistent::kAutoDepthMaxRows,
                                 short_persistent_budget_units(processors), static_cast<int>(unit.size()), unit.data(),
                                 processors.compute_units, has_finish ? 1 : 0);
                }
                return true;
            }();
            (void)receipt;
            const unsigned depth = short_persistent::resolve_depth(config.depth, args.max_tile_rows);
            const bool straight = short_straight_switch();
            switch (args.arithmetic) {
            case Arithmetic::pretile_fp16:
                return launch_short_pretile<Binding, Arithmetic::pretile_fp16>(args, stream, width, depth, straight);
            case Arithmetic::pretile_fp16_post_down:
                return launch_short_pretile<Binding, Arithmetic::pretile_fp16_post_down>(args, stream, width, depth, straight);
            default:
                return launch_short_pretile<Binding, Arithmetic::bf16>(args, stream, width, depth, straight);
            }
        }
    }
    return launch_decode<Binding, waves, false, false, true, true, true>(args, stream);
}

// SP3 format trait of the short schedule: BF16 arithmetic on the SP3 N128 wide image (args.nvfp4_pretile carries it)
// with the one-stage predecoded body (the depth-2 word runs and the FP16 fragments are NVFP4 forms).
template <class Binding>
inline hipError_t launch_short_sp3(const typename Binding::Args& args, hipStream_t stream) {
    static_assert(kSp3Operand<KernelWeights<Binding>>);
    constexpr unsigned waves = kSparseWorkgroupWaves;
    const unsigned panels = args.outputs / core::microscaled_pretile::kWideColumns;
    if (panels == 0U || args.count > std::numeric_limits<unsigned>::max() / panels || !args.nvfp4_pretile ||
        is_fp16(args.arithmetic))
        return hipErrorInvalidValue;
    if (short_straight_switch())
        return launch_decode<Binding, waves, false, true, true, true, true, 0U, Arithmetic::bf16,
                             core::microscaled_pretile::kWideColumns, false, 1U, true>(args, stream);
    return launch_decode<Binding, waves, false, true, true, true, true, 0U, Arithmetic::bf16>(args, stream);
}

template <class Binding, unsigned Waves>
inline hipError_t launch_sparse(const typename Binding::Args& args, hipStream_t stream) {
    if constexpr (decltype(std::declval<typename Binding::Tile>().weights)::kNvfp4) {
        if (args.nvfp4_pretile) {
            if (args.nvfp4_scales) return launch_decode<Binding, Waves, true, true>(args, stream);
            return launch_decode<Binding, Waves, false, true>(args, stream);
        }
        if (sparse_early_lookahead()) {
            if (args.nvfp4_scales) return launch_decode<Binding, Waves, true, false, true>(args, stream);
            return launch_decode<Binding, Waves, false, false, true>(args, stream);
        }
        if (args.nvfp4_scales) return launch_decode<Binding, Waves, true>(args, stream);
    }
    return launch_decode<Binding, Waves>(args, stream);
}

}  // namespace strix::moe_core::grouped_microscaled::register_wmma
