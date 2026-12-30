#pragma once

// Common hybrid RotLUT-2.75 / RotLUT-3.25 CUDA wrapper for TierStream and resident banks.
//
// Design goals:
//  1. Parameterized on format bits (275 or 325), model dims (kHidden, kLatent),
//     and a generic SlotLookup callback:
//       __device__ std::int32_t operator()(unsigned expert_id) const
//     which is directly compatible with TierStream `ts_dg_slot(&view, layer, id)`,
//     `ss_dg_slot_if_ready(...)`, or `DirectSlot` for resident contiguous banks.
//  2. Reusable __shared__ A8 + H64 staging (bit-exact with rot_lut325::device::stage_a8_row).
//  3. Decode fast path (T <= 4): stages z_codes/h_codes (int8 A8) + steps ONCE in __shared__
//     per block (eliminating 4x redundant L1 activation reloads seen in w2_routed_ts_kernel)
//     and uses __dp4a + ahead-by-1 software prefetch of weight tiles.
//  4. Prefill path (n_rows >= 8): routes to `imma_walk` (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
//     so each expert weight panel is decoded ONCE per 16/32 token tile instead of n_rows times.
//
// Layering: depends only on `cuda/core/*` and `core/*` headers; never includes model or
// TierStream headers directly. Callers pass their own `SlotLookup` functor.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/rot_lut275_device.hpp"
#include "core/rot_lut325_a8_device.hpp"
#include "cuda/core/common.cuh"
#include "cuda/core/rot_lut325_cuda.cuh"
#include "cuda/core/rot_lut_imma.cuh"

namespace strix::cuda::core::hybrid_rot_lut {

namespace rl325 = ::strix::core::rot_lut325;
namespace rld = ::strix::core::rot_lut325::device;
namespace rl275 = ::strix::core::rot_lut275;
namespace rcuda = ::strix::cuda::core::rot_lut325;

// ---------------------------------------------------------------------------
// Format traits (Bits = 275 or 325)
// ---------------------------------------------------------------------------
template <unsigned Bits>
struct FormatTraits;

template <>
struct FormatTraits<275U> {
    static constexpr unsigned kBits = 275U;
    struct Tables {
        using Format = rl275::device::Pair275;
        static constexpr auto x = rcuda::table(rl275::kX);
        static constexpr auto y = rcuda::table(rl275::kY);
        static constexpr auto x_levels = rcuda::signed_table(rl275::kX);
        static constexpr auto y_levels = rcuda::signed_table(rl275::kY);
    };
    using Format = rl275::device::Pair275;
    using Ops = rcuda::Warp32Of<Tables>;
    static constexpr unsigned kTileBytes = Format::kTileBytes;
};

template <>
struct FormatTraits<325U> {
    static constexpr unsigned kBits = 325U;
    using Tables = rcuda::Tables325;
    using Format = rl325::device::Pair325;
    using Ops = rcuda::Warp32Of<Tables>;
    static constexpr unsigned kTileBytes = Format::kTileBytes;
};

// ---------------------------------------------------------------------------
// SlotLookup adapters (compatible with TierStream ts_dg_slot or resident ptr)
// ---------------------------------------------------------------------------

// Default resident contiguous bank: expert_id maps 1:1 to slot index.
struct DirectSlot {
    unsigned num_experts{};
    __host__ __device__ __forceinline__ std::int32_t operator()(unsigned expert_id) const {
        return expert_id < num_experts ? static_cast<std::int32_t>(expert_id) : -1;
    }
};

// Generic byte-base + stride resolver for TierStream or resident arenas.
struct SlotArena {
    const std::uint8_t* base{};
    std::size_t stride{};
    __host__ __device__ __forceinline__ const std::uint8_t* ptr(std::int32_t slot) const {
        return base + static_cast<std::size_t>(slot) * stride;
    }
};

// ---------------------------------------------------------------------------
// Problem shape helper
// ---------------------------------------------------------------------------
template <unsigned Hidden, unsigned Latent>
struct HybridShape {
    static constexpr unsigned kHidden = Hidden;
    static constexpr unsigned kLatent = Latent;
    static constexpr unsigned kGroup = rl325::kGroup;  // 64
    static constexpr unsigned kHiddenGroups = Hidden / kGroup;
    static constexpr unsigned kLatentGroups = Latent / kGroup;
    static_assert(Hidden % kGroup == 0U, "kHidden must be a multiple of 64");
    static_assert(Latent % kGroup == 0U, "kLatent must be a multiple of 64");
};

// Aligned shared-memory bytes needed to stage `n_rows` A8+H64 vectors of width `cols`.
// Layout: [n_rows * groups * 64] int8 codes (16B aligned) + [n_rows * groups] float steps.
constexpr std::size_t a8_smem_bytes(unsigned n_rows, unsigned cols) noexcept {
    const std::size_t groups = cols / rl325::kGroup;
    const std::size_t code_bytes = static_cast<std::size_t>(n_rows) * groups * rl325::kGroup;
    const std::size_t step_bytes = static_cast<std::size_t>(n_rows) * groups * sizeof(float);
    const std::size_t aligned_codes = (code_bytes + 15U) & ~std::size_t{15U};
    return aligned_codes + ((step_bytes + 15U) & ~std::size_t{15U});
}

// View over a reusable __shared__ A8+H64 staging buffer.
struct A8SmemView {
    std::int8_t* codes{};  // [n_rows, groups * 64], 16B aligned
    float* steps{};        // [n_rows, groups]
    unsigned groups{};
    unsigned n_rows{};

    __device__ static __forceinline__ A8SmemView from_raw(void* raw, unsigned n_rows, unsigned cols) {
        const unsigned groups = cols / rl325::kGroup;
        const std::size_t code_bytes = static_cast<std::size_t>(n_rows) * groups * rl325::kGroup;
        const std::size_t aligned_codes = (code_bytes + 15U) & ~std::size_t{15U};
        auto* bytes = static_cast<std::uint8_t*>(raw);
        return {reinterpret_cast<std::int8_t*>(bytes),
                reinterpret_cast<float*>(bytes + aligned_codes),
                groups,
                n_rows};
    }

    __device__ __forceinline__ const uint4* group_codes_u4(unsigned row, unsigned g) const {
        return reinterpret_cast<const uint4*>(
            codes + (static_cast<std::size_t>(row) * groups + g) * rl325::kGroup);
    }

    __device__ __forceinline__ float group_step(unsigned row, unsigned g) const {
        return steps[static_cast<std::size_t>(row) * groups + g];
    }
};

// ---------------------------------------------------------------------------
// 1. Reusable __shared__ A8 + H64 staging (bit-exact with stage_a8_row)
// ---------------------------------------------------------------------------

// Stages one H64 group of `src` into A8 (`codes_out`, `step_out`).
// Must be called by a full 32-lane warp (lane = threadIdx.x & 31).
template <unsigned Bits>
__device__ __forceinline__ void stage_a8_h64_group(const float* __restrict__ src,
                                                   std::int8_t* __restrict__ codes_out,
                                                   float* __restrict__ step_out,
                                                   unsigned lane) {
    using Ops = typename FormatTraits<Bits>::Ops;
    const float lo = src[lane];
    const float hi = src[lane + 32U];
    const float a = rld::half_transform<Ops>(rl325::negative(lane) ? -lo : lo, lane);
    const float b = rld::half_transform<Ops>(rl325::negative(lane + 32U) ? -hi : hi, lane);
    const float u = (a + b) * 0.125F;
    const float v = (a - b) * 0.125F;
    float peak = fmaxf(rld::finite_magnitude(u), rld::finite_magnitude(v));
    peak = rld::peak_step<Ops, 1>(peak);
    peak = rld::peak_step<Ops, 2>(peak);
    peak = rld::peak_step<Ops, 4>(peak);
    peak = rld::peak_step<Ops, 8>(peak);
    peak = rld::peak_step<Ops, 16>(peak);
    const bool finite = peak <= 3.4028234663852886e38F;
    const bool coded = finite && peak != 0.0F;
    const float inv = coded && peak >= 0x1p-119F ? rl325::kCodeMax / peak : 0.0F;
    codes_out[lane] = coded ? rld::a8_code(u, peak, inv) : std::int8_t{0};
    codes_out[lane + 32U] = coded ? rld::a8_code(v, peak, inv) : std::int8_t{0};
    if (!lane) *step_out = finite ? peak / rl325::kCodeMax : __int_as_float(0x7fc00000);
}

// Cooperatively stage `n_rows` FP32 rows of width `cols` into `__shared__` A8+H64.
// Ends with __syncthreads() so all threads in the block can read `view`.
template <unsigned Bits>
__device__ __forceinline__ void stage_a8_h64_smem(const float* __restrict__ x,
                                                  A8SmemView view,
                                                  unsigned cols) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned num_warps = blockDim.x >> 5;
    const unsigned groups = cols / rl325::kGroup;
    const unsigned total = view.n_rows * groups;
    for (unsigned idx = warp; idx < total; idx += num_warps) {
        const unsigned r = idx / groups;
        const unsigned g = idx % groups;
        const std::size_t off = (static_cast<std::size_t>(r) * groups + g) * rl325::kGroup;
        stage_a8_h64_group<Bits>(x + off, view.codes + off, view.steps + idx, lane);
    }
    __syncthreads();
}

// Cooperatively load pre-staged global A8 (`codes`, `steps`) for `n_rows` (or routed row list)
// into reusable `__shared__` using cp.async (sm_80+). Ends with __syncthreads().
__device__ __forceinline__ void load_a8_to_smem_async(const std::int8_t* __restrict__ g_codes,
                                                      const float* __restrict__ g_steps,
                                                      const std::uint32_t* __restrict__ row_ids,
                                                      A8SmemView view) {
    const unsigned groups = view.groups;
    const unsigned n_u4 = view.n_rows * groups * 4U;  // 4 uint4s (64B) per group
    const unsigned n_steps = view.n_rows * groups;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (unsigned i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const unsigned g_idx = i >> 2;
        const unsigned r_local = g_idx / groups;
        const unsigned g = g_idx % groups;
        const unsigned r_src = row_ids ? row_ids[r_local] : r_local;
        const std::size_t src_off = (static_cast<std::size_t>(r_src) * groups + g) * rl325::kGroup + (i & 3U) * 16U;
        const std::size_t dst_off = static_cast<std::size_t>(i) * 16U;
        ::strix::cuda_core::cp_async_16(view.codes + dst_off, g_codes + src_off, true);
    }
    for (unsigned i = threadIdx.x; i < n_steps; i += blockDim.x) {
        const unsigned r_local = i / groups;
        const unsigned g = i % groups;
        const unsigned r_src = row_ids ? row_ids[r_local] : r_local;
        const std::size_t src_idx = static_cast<std::size_t>(r_src) * groups + g;
        ::strix::cuda_core::cp_async_f32(view.steps + i, g_steps + src_idx);
    }
    ::strix::cuda_core::cp_async_wait_all();
#else
    for (unsigned i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const unsigned g_idx = i >> 2;
        const unsigned r_local = g_idx / groups;
        const unsigned g = g_idx % groups;
        const unsigned r_src = row_ids ? row_ids[r_local] : r_local;
        const auto* src = reinterpret_cast<const uint4*>(
            g_codes + (static_cast<std::size_t>(r_src) * groups + g) * rl325::kGroup);
        reinterpret_cast<uint4*>(view.codes)[i] = src[i & 3U];
    }
    for (unsigned i = threadIdx.x; i < n_steps; i += blockDim.x) {
        const unsigned r_local = i / groups;
        const unsigned g = i % groups;
        const unsigned r_src = row_ids ? row_ids[r_local] : r_local;
        view.steps[i] = g_steps[static_cast<std::size_t>(r_src) * groups + g];
    }
#endif
    __syncthreads();
}

// Global A8+H64 staging kernel (for prefill n_rows >= 8 feeding imma_walk).
template <unsigned Bits>
__global__ void stage_a8_global_kernel(rld::StageA8 s) {
    if (s.count && blockIdx.y >= s.begins[*s.count]) return;
    rld::stage_a8_row<typename FormatTraits<Bits>::Ops>(s, blockIdx.y);
}

template <unsigned Bits>
inline cudaError_t launch_stage_a8_global(const rl325::StageA8Launch& args, cudaStream_t stream) {
    if (!args.valid()) return cudaErrorInvalidValue;
    const unsigned groups = args.columns / rl325::kGroup;
    const dim3 grid((groups + rld::kWaves - 1U) / rld::kWaves, args.rows);
    stage_a8_global_kernel<Bits><<<grid, rld::kThreads, 0, stream>>>(
        rld::StageA8{args.x.data(), args.codes.data(), args.steps.data(), groups, args.begins, args.count});
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 2. Decode fast path (T <= 4): __dp4a + software prefetch + SMEM z/h codes
// ---------------------------------------------------------------------------

// Params for a single-expert or routed decode launch (T in 1..4).
template <class SlotLookup>
struct DecodeDp4aArgs {
    SlotArena arenas[2];            // arenas[0] = primary (gate or down); arenas[1] = secondary (up if M=2)
    SlotLookup lookup;              // resolves expert_id -> slot index (>= 0) or < 0 if absent
    const std::int8_t* codes{};     // optional pre-staged global A8 codes [rows, cols]
    const float* steps{};           // optional pre-staged global A8 steps [rows, cols/64]
    const float* fp32_x{};          // optional raw FP32 input [rows, cols] (if codes == nullptr, stage in SMEM!)
    const std::uint32_t* experts{}; // [n_groups] expert id per blockIdx.y
    const std::uint32_t* row_ids{}; // optional [n_groups * T] or [T] input row map (nullptr -> 0..T-1)
    float* out{};                   // [n_groups * T, out_rows] (or routed output)
    unsigned out_rows{};
    unsigned cols{};
    unsigned lane_shift{};          // log2(lanes per output row), e.g., 2, 3, 4, 5
    unsigned n_tokens{};            // T in 1..4
    bool poison_missing{};          // write NaN if lookup returns < 0
};

// Decode kernel for T <= 4 tokens per expert group.
// Eliminates the 4x redundant L1 activation reloads found in w2_routed_ts_kernel by:
//   - Staging `z_codes`/`h_codes` + `steps` for all T tokens in __shared__ ONCE per block.
//   - Loading each weight tile with ahead-by-1 software prefetch (overlaps __ldg latency
//     with unpack + __dp4a).
//   - Reading the decoded weights across all T tokens from registers before advancing kstep.
//
// Grid:  (ceil(panels / Warps), n_groups)
// Block: Warps * 32 (default 128 threads = 4 warps)
template <unsigned Bits,
          class Epilogue,
          unsigned T,
          class SlotLookup,
          unsigned Warps = 4U,
          bool StageFp32InSmem = false>
__global__ __launch_bounds__(Warps * 32U) void decode_dp4a_kernel(DecodeDp4aArgs<SlotLookup> a) {
    static_assert(T >= 1U && T <= 4U, "decode_dp4a_kernel is specialized for T in 1..4");
    using Traits = FormatTraits<Bits>;
    using Ops = typename Traits::Ops;
    using Format = typename Traits::Format;
    constexpr unsigned M = Epilogue::kMatrices;
    static_assert(M == 1U || M == 2U, "Epilogue::kMatrices must be 1 or 2");

    const unsigned group = blockIdx.y;
    const unsigned expert = a.experts[group];
    const std::int32_t slot = a.lookup(expert);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned lanes = 1U << a.lane_shift;
    const unsigned within = lane & (lanes - 1U);
    const unsigned panels = a.out_rows / (rl325::kLanes >> a.lane_shift);
    const unsigned panel = blockIdx.x * Warps + warp;
    const unsigned row = (panel << (5U - a.lane_shift)) + (lane >> a.lane_shift);

    if (slot < 0) {
        if (a.poison_missing && panel < panels && !within) {
            const float nan_v = __int_as_float(0x7fc00000);
            #pragma unroll
            for (unsigned t = 0; t < T; ++t) {
                a.out[(static_cast<std::size_t>(group) * T + t) * a.out_rows + row] = nan_v;
            }
        }
        return;
    }

    // 1. Stage A8+H64 z_codes/h_codes + steps into reusable __shared__ ONCE per block.
    extern __shared__ std::uint8_t smem_raw[];
    A8SmemView act = A8SmemView::from_raw(smem_raw, T, a.cols);
    const std::uint32_t* group_rows = a.row_ids ? (a.row_ids + static_cast<std::size_t>(group) * T) : nullptr;
    if constexpr (StageFp32InSmem) {
        // Direct FP32 -> A8+H64 staging in SMEM (zero global round-trip for decode).
        stage_a8_h64_smem<Bits>(a.fp32_x + static_cast<std::size_t>(group) * T * a.cols, act, a.cols);
    } else {
        load_a8_to_smem_async(a.codes, a.steps, group_rows, act);
    }

    if (panel >= panels) return;

    const unsigned ksteps = act.groups >> a.lane_shift;
    const std::size_t panel_stride = static_cast<std::size_t>(ksteps) * Format::kTileBytes;
    const std::uint8_t* tile_ptr[M];
    #pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        tile_ptr[m] = a.arenas[m].ptr(slot) + static_cast<std::size_t>(panel) * panel_stride;
    }

    // 2. Software-prefetched __dp4a walk reusing SMEM activations across all T tokens.
    float sum[M][T]{};
    typename Format::Words pref[M];
    #pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        pref[m] = Format::load_global(tile_ptr[m], lane);
    }

    #pragma unroll 1
    for (unsigned step = 0; step < ksteps; ++step) {
        typename Format::Words cur[M];
        #pragma unroll
        for (unsigned m = 0; m < M; ++m) cur[m] = pref[m];
        const unsigned next_step = step + 1U < ksteps ? step + 1U : step;
        const std::size_t next_off = static_cast<std::size_t>(next_step) * Format::kTileBytes;
        #pragma unroll
        for (unsigned m = 0; m < M; ++m) {
            pref[m] = Format::load_global(tile_ptr[m] + next_off, lane);
        }

        const unsigned g = step * lanes + within;
        if constexpr (T == 1U) {
            const uint4* qp = act.group_codes_u4(0U, g);
            const uint4 q[4]{qp[0], qp[1], qp[2], qp[3]};
            const float x_step = act.group_step(0U, g);
            #pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                const float sc = Ops::widen(rl325::half_bits(cur[m].f)) * rl325::kUnit;
                const int dot = Format::template dot_group<Ops>(cur[m], q);
                sum[m][0] = fmaf(static_cast<float>(dot), sc * x_step, sum[m][0]);
            }
        } else {
            // Decode each matrix's 16 packed level words once and apply across all T tokens
            // directly from __shared__ (no 4x L1 global reloads!).
            #pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                unsigned level[16];
                Format::template levels<Ops>(cur[m], level);
                const float sc = Ops::widen(rl325::half_bits(cur[m].f)) * rl325::kUnit;
                #pragma unroll
                for (unsigned t = 0; t < T; ++t) {
                    const uint4* qp = act.group_codes_u4(t, g);
                    int dot = 0;
                    #pragma unroll
                    for (unsigned i = 0; i < 4U; ++i) {
                        const uint4 qv = qp[i];
                        dot = Ops::dot4(level[4U * i], qv.x, dot);
                        dot = Ops::dot4(level[4U * i + 1U], qv.y, dot);
                        dot = Ops::dot4(level[4U * i + 2U], qv.z, dot);
                        dot = Ops::dot4(level[4U * i + 3U], qv.w, dot);
                    }
                    sum[m][t] = fmaf(static_cast<float>(dot), sc * act.group_step(t, g), sum[m][t]);
                }
            }
        }
    }

    // 3. Butterfly reduction within `lanes` and write output.
    #pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        rld::reduce<Ops, 1>(sum[m], lanes);
        rld::reduce<Ops, 2>(sum[m], lanes);
        rld::reduce<Ops, 4>(sum[m], lanes);
        rld::reduce<Ops, 8>(sum[m], lanes);
        rld::reduce<Ops, 16>(sum[m], lanes);
    }
    if (!within) {
        #pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            if (t < a.n_tokens) {
                a.out[(static_cast<std::size_t>(group) * T + t) * a.out_rows + row] =
                    Epilogue::value(sum[0][t], sum[M - 1][t]);
            }
        }
    }
}

template <unsigned Bits, class Epilogue, class SlotLookup, unsigned Warps = 4U, bool StageFp32InSmem = false>
inline cudaError_t launch_decode_dp4a(const DecodeDp4aArgs<SlotLookup>& args,
                                      unsigned n_groups,
                                      cudaStream_t stream) {
    if (!n_groups || !args.out_rows || !args.cols || args.n_tokens == 0U || args.n_tokens > 4U) {
        return cudaErrorInvalidValue;
    }
    const unsigned panels = args.out_rows / (rl325::kLanes >> args.lane_shift);
    const dim3 grid((panels + Warps - 1U) / Warps, n_groups);
    const unsigned block = Warps * 32U;
    const auto dispatch = [&](auto tag) {
        constexpr unsigned T = decltype(tag)::value;
        const std::size_t smem = a8_smem_bytes(T, args.cols);
        decode_dp4a_kernel<Bits, Epilogue, T, SlotLookup, Warps, StageFp32InSmem>
            <<<grid, block, smem, stream>>>(args);
        return cudaGetLastError();
    };
    switch (args.n_tokens) {
        case 1U: return dispatch(std::integral_constant<unsigned, 1U>{});
        case 2U: return dispatch(std::integral_constant<unsigned, 2U>{});
        case 3U: return dispatch(std::integral_constant<unsigned, 3U>{});
        default: return dispatch(std::integral_constant<unsigned, 4U>{});
    }
}

// ---------------------------------------------------------------------------
// 3. Prefill path (n_rows >= 8): imma_walk (m16n8k32.s8.s8.s32) wrapper
// ---------------------------------------------------------------------------

inline constexpr unsigned kImmaMinRows = 8U;

// Decision predicate for routing to imma_walk vs decode_dp4a.
constexpr bool should_use_imma(unsigned n_rows, unsigned out_rows, unsigned lane_shift) noexcept {
    if (n_rows < kImmaMinRows) return false;
    const bool single_warp = (lane_shift == 2U && (out_rows % 16U) == 0U);
    return (out_rows % 8U) == 0U && (single_warp || lane_shift >= 4U);
}

// Direct wrapper over existing resident `rot_lut325::imma_walk` (contiguous expert banks).
template <unsigned Bits, class Epilogue>
inline cudaError_t launch_prefill_imma_direct(const rld::WalkA8& w,
                                              dim3 grid,
                                              cudaStream_t stream) {
    using Ops = typename FormatTraits<Bits>::Ops;
    return Ops::template launch_imma<Epilogue>(w, grid, stream);
}

// Slot-resolved `imma_walk` arguments (compatible with TierStream ts_dg_slot or DirectSlot).
template <class SlotLookup>
struct PrefillImmaArgs {
    SlotArena arenas[2];            // arenas[0] = primary (gate/down), arenas[1] = secondary (up)
    SlotLookup lookup;              // expert_id -> slot (>= 0) or < 0 if missing
    const std::int8_t* codes{};     // staged A8 codes [total_rows, groups * 64]
    const float* steps{};           // staged A8 steps [total_rows, groups]
    float* out{};                   // [total_pairs, rows]
    rld::Pairs pairs{};             // expert-major pair lists
    unsigned rows{};                // output rows (N)
    unsigned lane_shift{};          // 2, 4, or 5
    unsigned ksteps{};              // groups >> lane_shift
    unsigned panels{};              // rows / (32 >> lane_shift)
    unsigned groups{};              // cols / 64
    // A caller already iterating experts can pass one contiguous group by
    // value instead of uploading count, begins and experts for every launch.
    unsigned single_count{};
    unsigned single_expert{};
};

// Slot-resolved IMMA kernel using `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
// Resolves each expert's slot ONCE per block via `SlotLookup` and processes R = 16 (Wide)
// or R = 32 token pairs per expert panel load, avoiding re-reading the expert n_rows times.
template <unsigned Bits, class Epilogue, unsigned L, bool Wide, class SlotLookup>
__global__ void __launch_bounds__(L * 8, L == 4 ? 15 : 64 / L)
prefill_imma_slot_kernel(PrefillImmaArgs<SlotLookup> a) {
#if __CUDA_ARCH__ >= 800
    using Traits = FormatTraits<Bits>;
    using Ops = typename Traits::Ops;
    using Format = typename Traits::Format;
    Ops::pdl_wait();

    constexpr unsigned M = Epilogue::kMatrices;
    constexpr unsigned W = L / 4U;
    constexpr unsigned N = Wide ? 16U : 8U;
    constexpr unsigned R = Wide ? 16U : 32U;

    const unsigned group = blockIdx.y;
    if (a.pairs.count && group >= *a.pairs.count) return;
    const unsigned first = a.pairs.count ? a.pairs.begins[group] : group;
    const unsigned count = a.pairs.count ? (a.pairs.begins[group + 1] - first) : (a.single_count ? a.single_count : 1U);
    const unsigned expert = a.single_count ? a.single_expert : a.pairs.experts[group];
    const std::int32_t slot = a.lookup(expert);
    if (slot < 0) return;

    const unsigned warp = threadIdx.x / 32U;
    const unsigned lane = threadIdx.x % 32U;
    const unsigned row = lane / 4U;
    const unsigned k = lane % 4U;
    const unsigned col = blockIdx.x * N;

    __shared__ unsigned levels[W][32][17];
    __shared__ __align__(16) unsigned stage[W][4][16][16];
    __shared__ float partial[W][M][8][32];

    const std::uint8_t* expert_base[M];
    #pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        expert_base[m] = a.arenas[m].ptr(slot);
    }

    for (unsigned base = blockIdx.z * R; base < count; base += gridDim.z * R) {
        unsigned input[R / 8U];
        #pragma unroll
        for (unsigned i = 0; i < R / 8U; ++i) {
            const unsigned p = first + base + (base + row + i * 8U < count ? row + i * 8U : 0U);
            input[i] = a.pairs.rows ? a.pairs.rows[p] : (a.pairs.pair_inputs ? p : 0U);
        }

        #pragma unroll 1
        for (unsigned m = 0; m < M; ++m) {
            float sum[4][8]{};
            for (unsigned step = 0; step < a.ksteps; ++step) {
                const unsigned g = step * L + warp * 4U;
                if constexpr (Wide) {
                    #pragma unroll
                    for (unsigned b = 0; b < 4U; ++b) {
                        #pragma unroll
                        for (unsigned t = 0; t < 2U; ++t) {
                            const auto idx = static_cast<std::size_t>(input[t]) * a.groups + g + b;
                            const auto dst = __cvta_generic_to_shared(&stage[warp][b][row + t * 8U][4U * k]);
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                         :: "r"(unsigned(dst)), "l"(a.codes + idx * 64U + k * 16U) : "memory");
                        }
                    }
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }

                #pragma unroll
                for (unsigned n = 0; n < N / 8U; ++n) {
                    unsigned decoded[16];
                    const unsigned panel = (col + n * 8U + row) * L / 32U;
                    const std::size_t offset =
                        (static_cast<std::size_t>(panel) * a.ksteps + step) * Format::kTileBytes;
                    const auto words = Format::load(expert_base[m] + offset, (row * L + warp * 4U + k) % 32U);
                    Format::template levels<Ops>(words, decoded);
                    const float scale = Ops::widen(rl325::half_bits(words.f)) * rl325::kUnit;
                    if constexpr (Wide) {
                        rcuda::transpose_levels<1>(decoded, k);
                        rcuda::transpose_levels<2>(decoded, k);
                    } else {
                        __syncwarp();
                        #pragma unroll
                        for (unsigned j = 0; j < 16U; ++j) levels[warp][lane][j] = decoded[j];
                        __syncwarp();
                    }
                    if constexpr (Wide) {
                        if (n == 0U) {
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                            __syncwarp();
                        }
                    }

                    #pragma unroll
                    for (unsigned b = 0; b < 4U; ++b) {
                        #pragma unroll
                        for (unsigned r_tile = 0; r_tile < R / 16U; ++r_tile) {
                            const unsigned i = r_tile * 2U;
                            const unsigned t = n + r_tile;
                            const float s0 = __shfl_sync(0xffffffffU, scale, 8U * k + b);
                            const float s1 = __shfl_sync(0xffffffffU, scale, 8U * k + 4U + b);
                            const auto idx_a = static_cast<std::size_t>(input[i]) * a.groups + g + b;
                            const auto idx_c = static_cast<std::size_t>(input[i + 1U]) * a.groups + g + b;
                            const unsigned* q = Wide
                                ? stage[warp][b][row] + k
                                : reinterpret_cast<const unsigned*>(a.codes + idx_a * 64U) + k;
                            const unsigned* r = Wide
                                ? stage[warp][b][row + 8U] + k
                                : reinterpret_cast<const unsigned*>(a.codes + idx_c * 64U) + k;
                            const unsigned* weight = Wide ? decoded + b : levels[warp][row * 4U + b] + k;
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            #pragma unroll
                            for (unsigned h = 0; h < 16U; h += 8U) {
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                    : "r"(q[h]), "r"(r[h]), "r"(q[h + 4U]), "r"(r[h + 4U]),
                                      "r"(weight[h]), "r"(weight[h + 4U]));
                            }
                            float* acc = sum[b] + 4U * t;
                            acc[0] = fmaf(static_cast<float>(d0), s0 * a.steps[idx_a], acc[0]);
                            acc[1] = fmaf(static_cast<float>(d1), s1 * a.steps[idx_a], acc[1]);
                            acc[2] = fmaf(static_cast<float>(d2), s0 * a.steps[idx_c], acc[2]);
                            acc[3] = fmaf(static_cast<float>(d3), s1 * a.steps[idx_c], acc[3]);
                        }
                    }
                }
                if constexpr (Wide) __syncwarp();
            }

            #pragma unroll
            for (unsigned i = 0; i < 8U; ++i) {
                const float value = (sum[0][i] + sum[1][i]) + (sum[2][i] + sum[3][i]);
                if constexpr (W == 1U) {
                    static_assert(Wide && M == 1U);
                    const unsigned p = base + row + 8U * ((i / 2U) % 2U);
                    if (p < count) {
                        a.out[static_cast<std::size_t>(a.pairs.destination(first + p)) * a.rows +
                              col + 8U * (i / 4U) + 2U * k + (i % 2U)] = Epilogue::value(value, value);
                    }
                } else {
                    partial[warp][m][i][lane] = value;
                }
            }
        }
        if constexpr (W == 1U) continue;
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 8U / W; ++j) {
            const unsigned i = warp + j * W;
            const unsigned p = base + row + 8U * ((i / 2U) % (R / 8U));
            if (p < count) {
                float v[M][W];
                #pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    #pragma unroll
                    for (unsigned u = 0; u < W; ++u) v[m][u] = partial[u][m][i][lane];
                    #pragma unroll
                    for (unsigned d = 1; d < W; d *= 2U) {
                        #pragma unroll
                        for (unsigned u = 0; u < W; u += 2U * d) v[m][u] += v[m][u + d];
                    }
                }
                a.out[static_cast<std::size_t>(a.pairs.destination(first + p)) * a.rows +
                      col + (Wide ? 8U * (i / 4U) : 0U) + 2U * k + (i % 2U)] =
                    Epilogue::value(v[0][0], v[M - 1][0]);
            }
        }
        __syncthreads();
    }
#else
    (void)a;
#endif
}

template <unsigned Bits, class Epilogue, class SlotLookup>
inline cudaError_t launch_prefill_imma_slot(const PrefillImmaArgs<SlotLookup>& a,
                                            unsigned n_groups,
                                            unsigned z_tiles,
                                            cudaStream_t stream) {
    if (a.single_count && (n_groups != 1U || a.pairs.count)) return cudaErrorInvalidValue;
    if (!n_groups || !a.rows || !a.groups) return cudaErrorInvalidValue;
    const unsigned z = z_tiles ? z_tiles : 1U;
    dim3 grid(1U, n_groups, z);
    if ((a.rows % 16U) == 0U) {
        grid.x = a.rows / 16U;
        if constexpr (Epilogue::kMatrices == 1U) {
            if (a.lane_shift == 2U) {
                prefill_imma_slot_kernel<Bits, Epilogue, 4U, true, SlotLookup><<<grid, 32U, 0, stream>>>(a);
                return cudaGetLastError();
            }
        }
        if (a.lane_shift == 4U) {
            prefill_imma_slot_kernel<Bits, Epilogue, 16U, true, SlotLookup><<<grid, 128U, 0, stream>>>(a);
        } else {
            prefill_imma_slot_kernel<Bits, Epilogue, 32U, true, SlotLookup><<<grid, 256U, 0, stream>>>(a);
        }
        return cudaGetLastError();
    }
    grid.x = a.rows / 8U;
    if (a.lane_shift == 4U) {
        prefill_imma_slot_kernel<Bits, Epilogue, 16U, false, SlotLookup><<<grid, 128U, 0, stream>>>(a);
    } else {
        prefill_imma_slot_kernel<Bits, Epilogue, 32U, false, SlotLookup><<<grid, 256U, 0, stream>>>(a);
    }
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::hybrid_rot_lut
