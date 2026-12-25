#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#include "strix/moe_route_bf16.hpp"

#include "strix/device/launch_geometry.hpp"
// MoE router (one wave per row) and expert-output combine.
// Contracts and host oracles: include/strix/moe/route_policy.hpp (RoutePolicy, presets, route_select_ref) and
// include/strix/moe/combine.hpp (CombineForm, combine_ref). A family binds a preset (the policy is a template argument
// referring to the constexpr preset object, so every constant is an immediate) and its Math trait (exp with the family's
// bits). Compile with the engine's strict arithmetic flags (-ffp-contract=off -fno-fast-math, wave32).
//
// route_wave_kernel: lane l owns experts l + 32 i (experts % 32 == 0, experts <= 1024). Score s = sigmoid_score<Math>(z),
// key = route_ordered_key(s + bias); the k-pass selection is moe_core::route_wave_topk (XOR tree on the key bits, ties ->
// lower id), so the picks equal route_select_ref with RouteKey::ordered_bits. Lane 0 orders the picks (ascending id when
// the policy says so), sums the scores in output order from +0, adds renorm_eps and writes w = (s / den) * scale.
// Lifted from GLM-5 (src/glm/kernels/glm_tier_a.hip route_kernel / moe_combine_kernel). Checked finite rows may
// also bind float_serial: the ordered keys give the same picks for finite choices, including ties at signed zero.
#include "moe_core/route.hpp"
#include "strix/moe/route_policy.hpp"

#if defined(__HIPCC__)
#include "core/dense_linear.hpp"
#include "core/hip_block_arrival.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "moe_core/route_wave_grid.hpp"
#include "ops/a8/a8_quant_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/moe/combine.hpp"
#include <hip/hip_runtime.h>
#else
#include "cuda/core/resident_tail.cuh"
#include "strix/exec/descriptor.hpp"
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace strix::exec { struct StepBlock; }

namespace strix::moe_core {

#if defined(__HIPCC__)
inline constexpr unsigned kCheckedRouteRowsPerBlock = 1U;
#else
inline constexpr unsigned kCheckedRouteRowsPerBlock = 4U;
#endif

constexpr device::LaunchGeometry checked_route_launch(unsigned rows) {
    constexpr auto waves = kCheckedRouteRowsPerBlock;
    return {{(rows - 1U) / waves + 1U, 1, 1}, {waves * 32U, 1, 1}, 0};
}

template <const moe::RoutePolicy& P>
struct RouteWavePolicy {
    static constexpr std::uint32_t candidates = P.experts / 32, wave = 32;
    static_assert(P.experts % 32 == 0 && candidates <= 32, "route_wave_kernel: experts must fill the wave candidate mask");
    std::uint32_t lane;
    std::uint32_t* pick;
    template <class T>
    __device__ static T xor32(T value, int mask) {
#if defined(__HIPCC__)
        return strix::hip_wave32_dpp::xor32(value, static_cast<unsigned>(mask));
#else
        return __shfl_xor_sync(0xffffffffU, value, mask, 32);
#endif
    }
    __device__ static bool better(float a, std::uint32_t ai, float b, std::uint32_t bi) {
#if !defined(__HIPCC__)
        if constexpr (P.key == moe::RouteKey::float_serial) return a > b || (a == b && ai < bi);
#endif
        const std::uint32_t ka = __builtin_bit_cast(std::uint32_t, a), kb = __builtin_bit_cast(std::uint32_t, b);
        return ka > kb || (ka == kb && ai < bi);
    }
    __device__ void record(std::uint32_t slot, bool, float, std::uint32_t index) const {
        if (lane == 0) pick[slot] = index;  // every slot has a candidate: top_k <= experts
    }
};

// Which row each wave of a block routes. BlockRows: the checked route launch (kCheckedRouteRowsPerBlock waves per block,
// wave w of block b routes row b * kCheckedRouteRowsPerBlock + w). A kernel that routes inside a larger launch
// (moe_core/r1_route.hpp) supplies its own site: its wave count (the score scratch rows) and the row of a wave (a value
// >= rows leaves the wave idle), so every route of the R1 family runs this one body.
struct BlockRows {
    static constexpr unsigned kWaves = kCheckedRouteRowsPerBlock;
    __device__ static unsigned row(unsigned wave) { return blockIdx.x * kCheckedRouteRowsPerBlock + wave; }
};

#if defined(__HIPCC__)
struct GridRows {
    static constexpr unsigned kWaves = RouteWaveGrid::rows_per_block;
    __device__ static unsigned row(unsigned wave) { return RouteWaveGrid::row(blockIdx.x, wave); }
};
#endif

// logits / bias: [rows][experts] / [experts]; ids / w: [rows][top_k].
template <const moe::RoutePolicy& P, class Math, class Traits, class Site = BlockRows, bool Masked = false>
__device__ __forceinline__ void route_wave_body(const float* logits, const float* bias, std::uint32_t* ids,
                                               float* w, unsigned* status, unsigned rows, Site site = {},
                                               [[maybe_unused]] const exec::StepBlock* descriptor = nullptr) {
    // moe::validate(P) is checked by the host launchers (constexpr host function).
    static_assert(P.score == moe::RouteScore::sigmoid && P.selection_bias &&
                      (P.key == moe::RouteKey::ordered_bits || Traits::checked_status) &&
                      P.renormalize && (P.top_k > 1U || P.renorm_single),
                  "route_wave_kernel: sigmoid + selection bias, renormalised weights");
    using Pol = RouteWavePolicy<P>;
    constexpr std::uint32_t experts = P.experts, top_k = P.top_k;
    constexpr std::uint32_t all = Pol::candidates == 32U ? ~0U : (1U << Pol::candidates) - 1U;
    __shared__ float score_rows[Site::kWaves][experts];
    __shared__ std::uint32_t picked_rows[Site::kWaves][top_k];
    const unsigned wave = threadIdx.x / Pol::wave;
    const unsigned lane = threadIdx.x % Pol::wave;
    const unsigned r = site.row(wave);
    if (r >= rows) return;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if constexpr (Masked) {
        if (!exec::step_row_valid(*descriptor, r)) return;
    }
#endif
    auto* sg = score_rows[wave];
    auto* pick_s = picked_rows[wave];
    const float* lg = logits + static_cast<std::size_t>(r) * experts;
    float key[Pol::candidates];
    [[maybe_unused]] bool bad = false;
#pragma unroll
    for (unsigned i = 0; i < Pol::candidates; ++i) {
        const unsigned e = lane + 32 * i;
        const float v = moe::sigmoid_score<Math>(lg[e]);
        const float choice = v + bias[e];
        sg[e] = v;
#if defined(__HIPCC__)
        if constexpr (Traits::checked_status) bad |= !isfinite(lg[e]) || !isfinite(bias[e]);
        key[i] = __builtin_bit_cast(float, moe::route_ordered_key(choice));
#else
        if constexpr (Traits::checked_status) bad |= !isfinite(lg[e]) || !isfinite(bias[e]) || !isfinite(choice);
        if constexpr (P.key == moe::RouteKey::float_serial) key[i] = choice;
        else key[i] = __builtin_bit_cast(float, moe::route_ordered_key(choice));
#endif
    }
    if constexpr (Traits::checked_status) {
#if defined(__HIPCC__)
        if (__ballot(bad) != 0U) {
#else
        if (__any_sync(0xffffffffU, bad)) {
#endif
            for (unsigned k = lane; k < top_k; k += Pol::wave) {
                ids[static_cast<std::size_t>(r) * top_k + k] = experts;
                w[static_cast<std::size_t>(r) * top_k + k] = 0.0F;
            }
            if (lane == 0U) status[r] = 1U;
            return;
        }
    }
    route_wave_topk(key, all, experts, top_k, lane, Pol{lane, pick_s});
#if defined(__HIPCC__)
    if constexpr (Site::kWaves == 1U) {
        __syncthreads();
    } else {
        // Invalid and inactive waves can exit independently. Each live wave publishes only its own LDS row.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
#else
    __syncwarp();
#endif
    if (lane != 0) return;
    std::uint32_t pick[top_k];
    for (unsigned k = 0; k < top_k; ++k) pick[k] = pick_s[k];
    if constexpr (P.order == moe::RouteOrder::ascending_id) {
        for (unsigned a = 1; a < top_k; ++a)  // ascending id
            for (unsigned b = a; b > 0 && pick[b - 1] > pick[b]; --b) {
                const std::uint32_t t = pick[b];
                pick[b] = pick[b - 1];
                pick[b - 1] = t;
            }
    }
    float den = 0.0F;
    for (unsigned k = 0; k < top_k; ++k) {
        if constexpr (Traits::round_nearest) den = __fadd_rn(den, sg[pick[k]]);
        else den = den + sg[pick[k]];
    }
    if constexpr (Traits::round_nearest) den = __fadd_rn(den, P.renorm_eps);
    else den = den + P.renorm_eps;
    for (unsigned k = 0; k < top_k; ++k) {
        ids[static_cast<std::size_t>(r) * top_k + k] = pick[k];
        if constexpr (Traits::round_nearest) {
            w[static_cast<std::size_t>(r) * top_k + k] = __fmul_rn(__fdiv_rn(sg[pick[k]], den), P.scale);
        } else {
            w[static_cast<std::size_t>(r) * top_k + k] = (sg[pick[k]] / den) * P.scale;
        }
    }
    if constexpr (Traits::checked_status) status[r] = 0U;
}

template <const moe::RoutePolicy& P, class Math, class Traits>
__global__ __launch_bounds__(kCheckedRouteRowsPerBlock * 32U) void route_wave_status_entry(
    const float* logits, const float* bias, std::uint32_t* ids, float* w, unsigned* status, unsigned rows) {
    static_assert(Traits::checked_status);
    route_wave_body<P, Math, Traits>(logits, bias, ids, w, status, rows);
}

#if defined(__HIPCC__)
template <const moe::RoutePolicy& P, class Math, class Traits>
__global__ __launch_bounds__(RouteWaveGrid::threads_per_block) void route_wave_grid_entry(
    const float* logits, const float* bias, std::uint32_t* ids, float* w, unsigned* status, unsigned rows) {
    static_assert(Traits::checked_status);
    route_wave_body<P, Math, Traits, GridRows>(logits, bias, ids, w, status, rows);
}

// Projection policy of the fused BF16 router/top-k launch. wave_per_expert: the dense tight-row body, one expert per
// wave (experts / 4 CTAs); the EXACT bits. cta_per_expert: one CTA per expert with K split over its 4 waves (experts
// CTAs, every wave's loads issued together); another FP32 summation order, so a bit-changing FAST/TURBO lever that
// the model's profile resolves (never EXACT). Selection, ordering, weights and the After hook are the same code in both.
enum class RouteProjection : std::uint8_t { wave_per_expert, cta_per_expert };

namespace detail {

struct RouteAfterProjection {
    // The selector uses a wave fence inside the multi-wave projection CTA.
    static constexpr unsigned kWaves = 4U;
    unsigned first{};
    __device__ unsigned row(unsigned wave) const { return first + wave; }
};

// After: a grouped-launch hook (e.g. device_grouped::SparsePlanAfterRoute): before() runs in every CTA ahead of the
// projection, after(select) in the last-arrival CTA: it runs select() (the selection, which stores ids / weights /
// status) and then its epilogue, so it can overlap its own reads with the selection. NoRouteAfter = the incumbent launch.
struct NoRouteAfter {};

// Optional phase probe of an After hook (a test-only trait: production hooks have no stamp(), so no code is emitted).
// stamp(1) every CTA after its projection, stamp(2) the last-arrival CTA after the acquire, stamp(3) after the
// selection stores (5 and 6 inside it, see route_rank_body); the hook's own before()/after() bracket the launch.
template <class After>
concept RouteAfterStamps = requires(const After& a) { a.stamp(0U); };

// Selection of the grouped fused launch (the last-arrival CTA, all 4 waves): thread t owns experts t, t + 128, ...
// Each key goes to LDS once as (ordered key << 32) | ~id. An expert's rank is the number of larger words, i.e. of the
// (key, id) pairs ahead of it under RouteWavePolicy::better (key desc, then id asc: a strict total order), and
// rank < top_k is its slot. These are the picks of route_wave_topk's k passes in the same order, so ids, the weight
// sums and the status match route_wave_body bit for bit, without the k x log2(32) cross-lane chain of one wave.
// bias_r: the bias, loaded at kernel entry (off the post-arrival chain). mark(5) / mark(6): test-only sub-stamps.
inline constexpr unsigned kRankSelectThreads = RouteAfterProjection::kWaves * 32U;

template <const moe::RoutePolicy& P>
inline constexpr unsigned kRankOwned = (P.experts + kRankSelectThreads - 1U) / kRankSelectThreads;

template <const moe::RoutePolicy& P>
__device__ __forceinline__ void load_rank_bias(const float* bias, float (&bias_r)[kRankOwned<P>]) {
#pragma unroll
    for (unsigned i = 0; i < kRankOwned<P>; ++i) {
        const unsigned e = threadIdx.x + i * kRankSelectThreads;
        bias_r[i] = e < P.experts ? bias[e] : 0.0F;
    }
}

struct NoRankMark {
    __device__ void operator()(unsigned) const {}
};

template <const moe::RoutePolicy& P, class Math, class Traits, class Mark = NoRankMark>
__device__ __forceinline__ void route_rank_body(const float* logits, const float (&bias_r)[kRankOwned<P>],
                                                std::uint32_t* ids, float* w, unsigned* status, unsigned rows,
                                                const Mark& mark = {}) {
    // HIP orders on route_ordered_key for either RouteKey (as route_wave_body; checked status: the keys are finite).
    static_assert(P.score == moe::RouteScore::sigmoid && P.selection_bias && P.renormalize && P.experts % 4U == 0U &&
                      (P.top_k > 1U || P.renorm_single) && Traits::checked_status,
                  "route_rank_body: sigmoid + selection bias, renormalised weights, checked status");
    constexpr std::uint32_t experts = P.experts, top_k = P.top_k, owned = kRankOwned<P>;
    __shared__ __attribute__((aligned(16))) std::uint64_t keys[owned * kRankSelectThreads];
    __shared__ float sg[experts];
    __shared__ std::uint32_t pick_s[top_k];
    const unsigned t = threadIdx.x;
    for (unsigned r = 0; r < rows; ++r) {
        const float* lg = logits + static_cast<std::size_t>(r) * experts;
        std::uint64_t key[owned];
        bool bad = false;
#pragma unroll
        for (unsigned i = 0; i < owned; ++i) {
            const unsigned e = t + i * kRankSelectThreads;
            key[i] = 0U;
            if (e < experts) {
                const float l = lg[e];
                const float v = moe::sigmoid_score<Math>(l);
                bad |= !isfinite(l) || !isfinite(bias_r[i]);
                // (ordered key, ~id): one unsigned 64-bit order == RouteWavePolicy::better (key desc, then id asc)
                key[i] = (std::uint64_t{moe::route_ordered_key(v + bias_r[i])} << 32U) | std::uint32_t(~e);
                sg[e] = v;
            }
            keys[e] = key[i];  // padding slots (e >= experts) are never read
        }
        if (__syncthreads_or(bad)) {
            for (unsigned k = t; k < top_k; k += kRankSelectThreads) {
                ids[static_cast<std::size_t>(r) * top_k + k] = experts;
                w[static_cast<std::size_t>(r) * top_k + k] = 0.0F;
            }
            if (t == 0U) status[r] = 1U;
            continue;  // uniform: every thread saw the same verdict
        }
        mark(5U);
#pragma unroll
        for (unsigned i = 0; i < owned; ++i) {
            const unsigned e = t + i * kRankSelectThreads;
            if (e >= experts) break;
            // rank = #keys ahead: one 64-bit compare per key, broadcast LDS reads unrolled so they are in flight
            // together, four independent counters (no carry chain through one register).
            unsigned rank4[4] = {0U, 0U, 0U, 0U};
#pragma unroll 8
            for (unsigned q = 0; q < experts; q += 4U) {
#pragma unroll
                for (unsigned m = 0; m < 4U; ++m) rank4[m] += keys[q + m] > key[i] ? 1U : 0U;
            }
            const unsigned rank = (rank4[0] + rank4[1]) + (rank4[2] + rank4[3]);
            if (rank < top_k) pick_s[rank] = e;
        }
        __syncthreads();
        mark(6U);
        if (t == 0U) {
            std::uint32_t pick[top_k];
            for (unsigned k = 0; k < top_k; ++k) pick[k] = pick_s[k];
            if constexpr (P.order == moe::RouteOrder::ascending_id) {
                for (unsigned a = 1; a < top_k; ++a)  // ascending id
                    for (unsigned b = a; b > 0 && pick[b - 1] > pick[b]; --b) {
                        const std::uint32_t tmp = pick[b];
                        pick[b] = pick[b - 1];
                        pick[b - 1] = tmp;
                    }
            }
            float den = 0.0F;
            for (unsigned k = 0; k < top_k; ++k) {
                if constexpr (Traits::round_nearest) den = __fadd_rn(den, sg[pick[k]]);
                else den = den + sg[pick[k]];
            }
            if constexpr (Traits::round_nearest) den = __fadd_rn(den, P.renorm_eps);
            else den = den + P.renorm_eps;
            for (unsigned k = 0; k < top_k; ++k) {
                ids[static_cast<std::size_t>(r) * top_k + k] = pick[k];
                if constexpr (Traits::round_nearest) {
                    w[static_cast<std::size_t>(r) * top_k + k] = __fmul_rn(__fdiv_rn(sg[pick[k]], den), P.scale);
                } else {
                    w[static_cast<std::size_t>(r) * top_k + k] = (sg[pick[k]] / den) * P.scale;
                }
            }
            status[r] = 0U;
        }
        __syncthreads();  // the next row reuses keys / sg / pick_s
    }
}

// K-split projection (RouteProjection::cta_per_expert): CTA e computes logit e of every row. Thread t of the 4 waves
// takes the 16-byte weight chunks t, t + 128, ... (8 BF16 each), all of them loaded before the first FMA, and keeps one
// FP32 FMA chain per row in ascending chunk and element order; wave_sum32 reduces the lanes, then thread r sums the four
// wave partials as ((w0 + w1) + w2) + w3. Fixed order: the bits do not depend on the schedule, but they differ from
// the wave-per-expert body (another summation order), so the policy is bit-changing.
inline constexpr unsigned kKsplitThreads = RouteAfterProjection::kWaves * 32U;
inline constexpr unsigned kKsplitChunksInFlight = 4U;  // per thread: up to K = 4 x 128 x 8 = 4096 in one load group

template <unsigned Rows>
__device__ __forceinline__ void ksplit_route_projection(const core::dense_linear::View& w, const float* x,
                                                        float* logits, unsigned nrows) {
    const unsigned e = blockIdx.x, tid = threadIdx.x, wave = tid / 32U;
    const unsigned chunks = w.inputs / 8U;
    const std::uint8_t* row = w.data + std::size_t(e) * w.row_bytes;
    float acc[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) acc[r] = 0.0F;
    for (unsigned base = tid; base < chunks; base += kKsplitChunksInFlight * kKsplitThreads) {
        uint4 wv[kKsplitChunksInFlight];
#pragma unroll
        for (unsigned i = 0; i < kKsplitChunksInFlight; ++i) {
            const unsigned p = base + i * kKsplitThreads;
            wv[i] = p < chunks ? *reinterpret_cast<const uint4*>(row + std::size_t(p) * 16U) : make_uint4(0U, 0U, 0U, 0U);
        }
#pragma unroll
        for (unsigned i = 0; i < kKsplitChunksInFlight; ++i) {
            const unsigned p = base + i * kKsplitThreads;
            if (p >= chunks) break;
            const std::uint32_t pair[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const unsigned in_row = r < nrows ? r : 0U;  // unused bucket rows alias row 0, never stored
                const float4* xv = reinterpret_cast<const float4*>(x + std::size_t(in_row) * w.inputs) + 2U * p;
                const float4 a = xv[0], b = xv[1];
                const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const std::uint32_t bits = j % 2U == 0U ? pair[j / 2U] << 16U : pair[j / 2U] & 0xffff0000U;
                    acc[r] = __builtin_fmaf(__builtin_bit_cast(float, bits), xs[j], acc[r]);
                }
            }
        }
    }
    __shared__ float partial[RouteAfterProjection::kWaves][Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const float s = core::dense_linear::wave_sum32(acc[r]);
        if (tid % 32U == 0U) partial[wave][r] = s;
    }
    __syncthreads();
    if (tid < Rows && tid < nrows)
        logits[std::size_t(tid) * w.outputs + e] =
            ((partial[0][tid] + partial[1][tid]) + partial[2][tid]) + partial[3][tid];
}

template <unsigned Bucket, bool Grouped, class Policy, class Math, class Traits, class After = NoRouteAfter,
          RouteProjection Projection = RouteProjection::wave_per_expert>
__global__ __launch_bounds__(128) void bf16_route_topk_hip(
    core::dense_linear::View view, const float* input, float* logits, const float* bias,
    std::uint32_t* ids, float* weights, unsigned* status, unsigned* arrivals, unsigned rows, After after = {}) {
    namespace dense = core::dense_linear;
    constexpr auto format = core::weight_decode::Format::bf16;
    constexpr bool hooked = !std::is_same_v<After, NoRouteAfter>;
    static_assert(Grouped || !hooked, "bf16_route_topk_hip: the After hook needs the grouped arrival");
    if constexpr (hooked) after.before();
    [[maybe_unused]] float bias_r[kRankOwned<Policy::value>];
    if constexpr (Grouped) load_rank_bias<Policy::value>(bias, bias_r);  // off the post-arrival chain
    if constexpr (Projection == RouteProjection::cta_per_expert) {
        ksplit_route_projection<Bucket>(view, input, logits, rows);
    } else {
        // Give each wave one output. This keeps fewer FP32 row accumulators
        // and weight fragments live in the fused projection/selection kernel.
        dense::body<Bucket, 1U, format, dense::Epilogue::store_tight_rows>(
            view, view, input, logits, rows, blockIdx.x);
    }

    if constexpr (!Grouped) {
        // Keep the packed R1 singleton's publication sequence.
        __shared__ bool last;
        if (threadIdx.x % 32U == 0U) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0U)
            last = __hip_atomic_fetch_add(status, 1U, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1U;
        __syncthreads();
        if (last && threadIdx.x < 32U) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            route_wave_body<Policy::value, Math, Traits, RouteAfterProjection>(logits, bias, ids, weights, status, 1U);
        }
    } else {
        if constexpr (RouteAfterStamps<After>) after.stamp(1U);
        if (!core::hip_last_arrival(arrivals, gridDim.x)) return;
        if constexpr (RouteAfterStamps<After>) after.stamp(2U);
        const auto select = [&] {
            if constexpr (RouteAfterStamps<After>)
                route_rank_body<Policy::value, Math, Traits>(logits, bias_r, ids, weights, status, rows,
                                                             [&](unsigned phase) { after.stamp(phase); });
            else
                route_rank_body<Policy::value, Math, Traits>(logits, bias_r, ids, weights, status, rows);
            if constexpr (RouteAfterStamps<After>) after.stamp(3U);
        };
        if constexpr (hooked) after.after(select);
        else select();
    }
}

}  // namespace detail

// Grouped route (the sparse plan's carrier): fused router/top-k on by default, ids E/F checked equal on that path.
inline bool hip_bf16_route_topk_enabled() {
    static const bool enabled = ::strix::env_flag_default_on("STRIX_HIP_MOE_ROUTE_TOPK");
    return enabled;
}
// Ungrouped route (packed MoE): its own switch, default off until its own ids check covers it; "1" opts in.
inline bool hip_bf16_route_topk_ungrouped_enabled() {
    static const bool enabled = ::strix::env_flag_default_off("STRIX_HIP_MOE_ROUTE_TOPK_UNGROUPED");
    return enabled;
}

// tight_router: the separate router would run the tight BF16 rows
// (ResidentDensePolicy::hip_fused_router()); false declines so fused == unfused bits.
// The status word is zero on entry and has the usual checked-router value
// on exit. Each in-flight call owns its logits and status until completion.
template <class Policy, class Math, class Traits>
std::optional<hipError_t> try_enqueue_bf16_route_topk(
    unsigned rows, unsigned width, const float* input, const std::uint16_t* router, float* logits,
    const float* bias, std::uint32_t* ids, float* weights, unsigned* status, hipStream_t stream,
    bool tight_router, bool enabled = hip_bf16_route_topk_enabled()) {
    static_assert(moe::validate(Policy::value) == nullptr && Traits::checked_status);
    if (!enabled || !tight_router || rows != 1U || width == 0U || width % 16U != 0U || !input || !router ||
        reinterpret_cast<std::uintptr_t>(input) % 16U != 0U || reinterpret_cast<std::uintptr_t>(router) % 16U != 0U ||
        !logits || !bias || !ids || !weights || !status)
        return std::nullopt;
    constexpr unsigned experts = Policy::value.experts;
    const core::dense_linear::View view{reinterpret_cast<const std::uint8_t*>(router), width, experts,
                                        std::size_t{width} * sizeof(*router)};
    constexpr unsigned waves = detail::RouteAfterProjection::kWaves;
    hipLaunchKernelGGL((detail::bf16_route_topk_hip<1U, false, Policy, Math, Traits>),
                       dim3(experts / waves), dim3(waves * 32U), 0, stream,
                       view, input, logits, bias, ids, weights, status, nullptr, 1U);
    return hipGetLastError();
}

// Grid of the grouped router/top-k launch (four waves per CTA): one output per wave, or one per CTA (K-split).
template <class Policy>
constexpr unsigned grouped_route_topk_blocks(RouteProjection projection = RouteProjection::wave_per_expert) {
    return projection == RouteProjection::cta_per_expert
               ? Policy::value.experts
               : (Policy::value.experts - 1U) / detail::RouteAfterProjection::kWaves + 1U;
}
inline constexpr unsigned kGroupedRouteTopkThreads = detail::RouteAfterProjection::kWaves * 32U;

// Host admission of try_enqueue_grouped_bf16_route_topk (no launch).
inline bool grouped_bf16_route_topk_admits(
    grouped_microscaled::Schedule schedule, unsigned rows, unsigned width, const float* input,
    const std::uint16_t* router, const float* logits, const float* bias, const std::uint32_t* ids,
    const float* weights, const unsigned* status, const unsigned* arrivals, bool tight_router) {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_ROUTE_TOPK", false, EnvFlagMatch::exact);
    const bool fused = schedule == grouped_microscaled::Schedule::short_wmma || enabled;
    if (!fused || !tight_router || !grouped_microscaled::is_sparse_decode(schedule) ||
        rows == 0U || rows > grouped_microscaled::kSparseDecodeRows || width == 0U || width % 16U != 0U ||
        !input || !router || reinterpret_cast<std::uintptr_t>(input) % 16U != 0U ||
        reinterpret_cast<std::uintptr_t>(router) % 16U != 0U || !logits || !bias || !ids || !weights ||
        !status || !arrivals || status == arrivals)
        return false;
    namespace arch = hip::arch;
    return arch::target_from_name(arch::detail::current_device_caps().arch) == arch::Target::Gfx1151;
}

// Same BF16 dense body and checked selector as the separate launches. The
// caller supplies a zeroed visit word for arrivals, distinct from router status.
// The subsequent CSR sets the visit word to its final failure verdict.
template <class Policy, class Math, class Traits, class After = detail::NoRouteAfter>
std::optional<hipError_t> try_enqueue_grouped_bf16_route_topk(
    grouped_microscaled::Schedule schedule, unsigned rows, unsigned width, const float* input,
    const std::uint16_t* router, float* logits, const float* bias, std::uint32_t* ids, float* weights,
    unsigned* status, unsigned* arrivals, hipStream_t stream, bool tight_router, const After& after = {},
    RouteProjection projection = RouteProjection::wave_per_expert) {
    static_assert(moe::validate(Policy::value) == nullptr && Traits::checked_status);
    if (!grouped_bf16_route_topk_admits(schedule, rows, width, input, router, logits, bias, ids, weights, status,
                                        arrivals, tight_router))
        return std::nullopt;
    constexpr unsigned experts = Policy::value.experts;
    constexpr unsigned waves = detail::RouteAfterProjection::kWaves;
    const core::dense_linear::View view{reinterpret_cast<const std::uint8_t*>(router), width, experts,
                                        std::size_t{width} * sizeof(*router)};
    const auto launch = [&]<unsigned Bucket>() {
        if (projection == RouteProjection::cta_per_expert)
            hipLaunchKernelGGL((detail::bf16_route_topk_hip<Bucket, true, Policy, Math, Traits, After,
                                                            RouteProjection::cta_per_expert>),
                               dim3(grouped_route_topk_blocks<Policy>(projection)), dim3(waves * 32U), 0, stream,
                               view, input, logits, bias, ids, weights, status, arrivals, rows, after);
        else
            hipLaunchKernelGGL((detail::bf16_route_topk_hip<Bucket, true, Policy, Math, Traits, After>),
                               dim3(grouped_route_topk_blocks<Policy>()), dim3(waves * 32U), 0, stream,
                               view, input, logits, bias, ids, weights, status, arrivals, rows, after);
        return hipGetLastError();
    };
    if (rows == 1U) return launch.template operator()<1U>();
    if (rows == 2U) return launch.template operator()<2U>();
    if (rows <= 4U) return launch.template operator()<4U>();
    return launch.template operator()<8U>();
}

// The four-argument entry (GLM and HY4) keeps its own body; route_wave_body above is the checked trait form of the
// same algorithm (same score, key, top-k, ordering and renormalisation steps). Its tail runs on the whole wave: lane
// k < top_k takes pick k to its output slot (its rank among the distinct picks for ascending ids, else k), then every
// lane sums the scores in output order from +0 as the serial lane-0 tail did, so ids and w keep their bits.
template <const moe::RoutePolicy& P, class Math>
__global__ void route_wave_kernel(const float* logits, const float* bias, std::uint32_t* ids, float* w) {
    static_assert(moe::validate(P) == nullptr, "route_wave_kernel: invalid policy");
    static_assert(P.score == moe::RouteScore::sigmoid && P.selection_bias && P.key == moe::RouteKey::ordered_bits &&
                      P.renormalize && (P.top_k > 1U || P.renorm_single),
                  "route_wave_kernel: sigmoid + selection bias, ordered keys, renormalised weights");
    using Pol = RouteWavePolicy<P>;
    constexpr std::uint32_t experts = P.experts, top_k = P.top_k;
    constexpr std::uint32_t all = Pol::candidates == 32U ? ~0U : (1U << Pol::candidates) - 1U;
    __shared__ float sg[experts];
    static_assert(top_k <= Pol::wave, "route_wave_kernel: one pick per lane in the tail");
    __shared__ std::uint32_t pick_s[top_k], out_s[top_k];
    const unsigned r = blockIdx.x, lane = threadIdx.x;
    const float* lg = logits + static_cast<std::size_t>(r) * experts;
    float key[Pol::candidates];
#pragma unroll
    for (unsigned i = 0; i < Pol::candidates; ++i) {
        const unsigned e = lane + 32 * i;
        const float v = moe::sigmoid_score<Math>(lg[e]);
        sg[e] = v;
        key[i] = __builtin_bit_cast(float, moe::route_ordered_key(v + bias[e]));
    }
    route_wave_topk(key, all, experts, top_k, lane, Pol{lane, pick_s});
    __syncthreads();
    const bool owner = lane < top_k;
    const std::uint32_t id = pick_s[owner ? lane : 0U];
    std::uint32_t slot = lane;
    if constexpr (P.order == moe::RouteOrder::ascending_id) {  // the picks are distinct ids
        slot = 0U;
#pragma unroll
        for (unsigned k = 0; k < top_k; ++k) slot += pick_s[k] < id ? 1U : 0U;
    }
    if (owner) out_s[slot] = id;
    __syncthreads();
    float den = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < top_k; ++k) den = den + sg[out_s[k]];
    den = den + P.renorm_eps;
    if (!owner) return;
    const std::uint32_t out = out_s[lane];
    ids[static_cast<std::size_t>(r) * top_k + lane] = out;
    w[static_cast<std::size_t>(r) * top_k + lane] = (sg[out] / den) * P.scale;
}

__device__ __forceinline__ float combine_bf16(float x) {
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, x);
    if ((bits & 0x7f800000U) == 0x7f800000U && (bits & 0x7fffffU)) return x;
    return __builtin_bit_cast(float, (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U);
}

// w: [rows][TopK] (bf16_steps: may be null = unit weights); eo: [rows][TopK][Width]; shared (base): [rows][Width]
// (fma_f32: required; bf16_steps: may be null); y: [rows][Width]. Grid: (ceil(Width / 256), rows) x 256 threads.
// RoundEo: each eo operand is read as its bfloat16 rounding (combine_bf16 == ds41::round_to_bf16 bits), i.e. the
// value a separate glu::epilogue<bf16> launch over eo would have stored: that launch folds into the combine.
template <moe::CombineForm Form, unsigned TopK, unsigned Width, bool RoundEo, bool Compact = false, bool EmitA8 = false>
__device__ __forceinline__ void combine_body(
    const float* w, const std::conditional_t<Compact, std::uint16_t, float>* eo, const float* shared, float* y,
    unsigned top_k = TopK, unsigned width = Width, [[maybe_unused]] ops::a8::Rows a8_out = {}) {
    static_assert(!Compact || (Form == moe::CombineForm::bf16_steps && !RoundEo));
    static_assert(!EmitA8 || Form == moe::CombineForm::bf16_steps, "moe combine: EmitA8 is bound for bf16_steps only");
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= width) return;
    if constexpr (Form == moe::CombineForm::fma_f32) {
        static_assert(!RoundEo, "moe combine: RoundEo is bound for bf16_steps only");
        float acc = 0.0F;
        for (unsigned k = 0; k < TopK; ++k)
            acc = __builtin_fmaf(w[static_cast<std::size_t>(r) * TopK + k], eo[(static_cast<std::size_t>(r) * TopK + k) * Width + d], acc);
        y[static_cast<std::size_t>(r) * Width + d] = acc + shared[static_cast<std::size_t>(r) * Width + d];
    } else if constexpr (Form == moe::CombineForm::f32_steps_bf16) {
        static_assert(!RoundEo, "moe combine: RoundEo is bound for bf16_steps only");
        float acc = 0.0F;
        for (unsigned k = 0; k < TopK; ++k) {
            const float wk = w == nullptr ? 1.0F : w[static_cast<std::size_t>(r) * TopK + k];
            acc = __fadd_rn(acc, __fmul_rn(wk, eo[(static_cast<std::size_t>(r) * TopK + k) * Width + d]));
        }
        const std::size_t at = static_cast<std::size_t>(r) * Width + d;
        y[at] = combine_bf16(shared == nullptr ? acc : __fadd_rn(acc, shared[at]));
    } else {
        float acc = 0.0F;
        for (unsigned k = 0; k < top_k; ++k) {
            const std::size_t slot = static_cast<std::size_t>(r) * top_k + k;
            const std::size_t at = slot * width + d;
            const float e = [&] {
                if constexpr (Compact) return moe_route_bf16_load(eo, at);
                else return RoundEo ? combine_bf16(eo[at]) : eo[at];
            }();
            const float term = w == nullptr ? e : combine_bf16(e * w[slot]);
            acc = combine_bf16(acc + term);
        }
        const std::size_t at = static_cast<std::size_t>(r) * width + d;
        float out = shared == nullptr ? acc : combine_bf16(acc + shared[at]);
        if constexpr (EmitA8) {
            if (y != nullptr) y[at] = out;
            asm volatile("" : "+v"(out));
            ops::a8::store_group(a8_out, r, d, out);
        } else {
            y[at] = out;
        }
    }
}
template <moe::CombineForm Form, unsigned TopK, unsigned Width>
__global__ void combine_kernel(const float* w, const float* eo, const float* shared, float* y) {
    combine_body<Form, TopK, Width, false>(w, eo, shared, y);
}
template <moe::CombineForm Form, unsigned TopK, unsigned Width>
__global__ void combine_rounded_eo_kernel(const float* w, const float* eo, const float* shared, float* y) {
    combine_body<Form, TopK, Width, true>(w, eo, shared, y);
}

static __global__ void combine_compact_bf16_kernel(const float* w, const std::uint16_t* eo, float* y,
                                                   unsigned top_k, unsigned width) {
    combine_body<moe::CombineForm::bf16_steps, 0U, 0U, false, true>(w, eo, nullptr, y, top_k, width);
}

static __global__ __launch_bounds__(256) void combine_compact_bf16_a8_kernel(
    const float* w, const std::uint16_t* eo, const float* shared, float* y,
    ops::a8::Rows a8_out, unsigned top_k, unsigned width) {
    combine_body<moe::CombineForm::bf16_steps, 0U, 0U, false, true, true>(w, eo, shared, y, top_k, width, a8_out);
}

inline void enqueue_combine_compact_bf16(const float* w, const std::uint16_t* eo, float* y,
                                         unsigned rows, unsigned top_k, unsigned width, hipStream_t stream) {
    if (rows == 0U) return;
    hipLaunchKernelGGL(combine_compact_bf16_kernel, dim3((width + 255U) / 256U, rows), dim3(256), 0, stream,
                       w, eo, y, top_k, width);
}

// Optional A8 epilogue variant of enqueue_combine_compact_bf16: computes the exact same BF16 combine output and
// quantizes each 32-value group in wave32 registers (ops::a8::store_group), bitwise identical to
// enqueue_combine_compact_bf16 + ds41::enqueue_quantize_a8. `y` may be null for A8-only output; `w` may be null
// for unit weights; `shared` is an optional [rows][width] base added before rounding and A8 emission.
inline hipError_t enqueue_combine_compact_bf16_a8(const float* w, const std::uint16_t* eo, float* y,
                                                  const ops::a8::Rows& a8_out, unsigned rows, unsigned top_k,
                                                  unsigned width, hipStream_t stream,
                                                  const float* shared = nullptr) {
    if (rows == 0U) return hipSuccess;
    if (!eo || top_k == 0U || width == 0U || width > 0xFFFFFF00U || (width % 32U) != 0U || rows > 65535U ||
        !a8_out.codes || !a8_out.deltas || !a8_out.sums ||
        a8_out.pitch < width || (a8_out.pitch % 32U) != 0U) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(combine_compact_bf16_a8_kernel, dim3((width + 255U) / 256U, rows), dim3(256U), 0, stream,
                       w, eo, shared, y, a8_out, top_k, width);
    return hipGetLastError();
}

// Host entries (instantiate in the binding TU; the policy / form / shape are template arguments).
template <const moe::RoutePolicy& P, class Math>
void enqueue_route_wave(const float* logits, const float* bias, std::uint32_t* ids, float* w, unsigned rows, hipStream_t stream) {
    if (rows == 0U) return;
    hipLaunchKernelGGL((route_wave_kernel<P, Math>), dim3(rows), dim3(32), 0, stream, logits, bias, ids, w);
}
template <const moe::RoutePolicy& P, class Math, class Traits>
hipError_t enqueue_route_wave(const float* logits, const float* bias, std::uint32_t* ids, float* w,
                              unsigned* status, unsigned rows, hipStream_t stream) {
    static_assert(moe::validate(P) == nullptr, "route_wave_kernel: invalid policy");
    if (rows == 0U || !logits || !bias || !ids || !w || !status) return hipErrorInvalidValue;
    hipLaunchKernelGGL((route_wave_status_entry<P, Math, Traits>), dim3(rows), dim3(32U), 0, stream, logits, bias,
                       ids, w, status, rows);
    return hipGetLastError();
}
template <moe::CombineForm Form, unsigned TopK, unsigned Width>
void enqueue_combine(const float* w, const float* eo, const float* shared, float* y, unsigned rows, hipStream_t stream) {
    if (Form == moe::CombineForm::fma_f32 && (w == nullptr || shared == nullptr)) throw std::invalid_argument("moe combine: fma_f32 needs w and shared");
    if (rows == 0U) return;
    hipLaunchKernelGGL((combine_kernel<Form, TopK, Width>), dim3((Width + 255U) / 256U, rows), dim3(256), 0, stream, w, eo, shared, y);
}
// The same combine with every eo operand rounded to bfloat16 on read (combine_rounded_eo_kernel): bitwise the
// pair glu::launch_epilogue<bf16>(eo) + enqueue_combine, one launch fewer.
template <moe::CombineForm Form, unsigned TopK, unsigned Width>
void enqueue_combine_rounded_eo(const float* w, const float* eo, const float* shared, float* y, unsigned rows, hipStream_t stream) {
    static_assert(Form == moe::CombineForm::bf16_steps, "moe combine: RoundEo is bound for bf16_steps only");
    if (rows == 0U) return;
    hipLaunchKernelGGL((combine_rounded_eo_kernel<Form, TopK, Width>), dim3((Width + 255U) / 256U, rows), dim3(256), 0, stream, w, eo,
                       shared, y);
}

// Policy-type entry: Policy::value names the route policy. The HIP form forwards to the reference entry above
// (same kernel instantiation). CUDA kernels take the policy as a type because nvcc's host stub cannot name an
// inline variable used as a reference template argument of a __global__ function under MSVC.
template <class Policy, class Math, class Traits>
hipError_t enqueue_route_wave(const float* logits, const float* bias, std::uint32_t* ids, float* w,
                              unsigned* status, unsigned rows, hipStream_t stream) {
    return enqueue_route_wave<Policy::value, Math, Traits>(logits, bias, ids, w, status, rows, stream);
}

// Explicit wave32 policy. Short row counts use the checked one-wave launch.
template <class Policy, class Math, class Traits>
hipError_t enqueue_route_wave_grid(const float* logits, const float* bias, std::uint32_t* ids, float* w,
                                   unsigned* status, unsigned rows, hipStream_t stream) {
    static_assert(moe::validate(Policy::value) == nullptr, "route_wave_kernel: invalid policy");
    if (!RouteWaveGrid::admits(rows)) {
        return enqueue_route_wave<Policy, Math, Traits>(logits, bias, ids, w, status, rows, stream);
    }
    if (!logits || !bias || !ids || !w || !status) return hipErrorInvalidValue;
    hipLaunchKernelGGL((route_wave_grid_entry<Policy::value, Math, Traits>), dim3(RouteWaveGrid::blocks(rows)),
                       dim3(RouteWaveGrid::threads_per_block), 0, stream, logits, bias, ids, w, status, rows);
    return hipGetLastError();
}

#else
template <class Policy, class Math, class Traits, bool Pdl>
__global__ __launch_bounds__(kCheckedRouteRowsPerBlock * 32U) void route_wave_policy_entry(
    const float* logits, const float* bias, std::uint32_t* ids, float* w, unsigned* status, unsigned rows) {
    static_assert(Traits::checked_status);
    if constexpr (Pdl) {
        const unsigned offset = threadIdx.x * 32U;  // one lead per 128-byte line
        if (offset < Policy::value.experts) cuda_core::prefetch_l2(bias + offset);
        (void)cuda_core::pdl_wait();
        cuda_core::pdl_trigger();
    }
    route_wave_body<Policy::value, Math, Traits>(logits, bias, ids, w, status, rows);
}

template <class Policy, class Math, class Traits, bool Pdl = false>
cudaError_t enqueue_route_wave(const float* logits, const float* bias, std::uint32_t* ids, float* w,
                               unsigned* status, unsigned rows, cudaStream_t stream) {
    static_assert(moe::validate(Policy::value) == nullptr, "route_wave_kernel: invalid policy");
    if (rows == 0U) return cudaSuccess;
    if (!logits || !bias || !ids || !w || !status || rows > 0x7fffffffU) return cudaErrorInvalidValue;
    const auto shape = checked_route_launch(rows);
    const auto kernel = route_wave_policy_entry<Policy, Math, Traits, Pdl>;
    const auto grid = shape.template grid<dim3>(), block = shape.template block<dim3>();
    if constexpr (!Pdl) {
        return cuda_core::resident_tail::launch_variants(kernel, route_wave_policy_entry<Policy, Math, Traits, true>,
            grid, block, shape.shared_bytes, stream, logits, bias, ids, w, status, rows);
    } else {
        kernel<<<grid, block, shape.shared_bytes, stream>>>(logits, bias, ids, w, status, rows);
        return cudaGetLastError();
    }
}

template <unsigned Rows, class Policy, class Math, class Traits>
__global__ __launch_bounds__(kCheckedRouteRowsPerBlock * 32U) void route_wave_step_entry(
    const float* logits, const float* bias, std::uint32_t* ids, float* w, unsigned* status,
    const exec::StepBlock* step, bool overlap) {
    cuda_core::resident_tail::enter_if(overlap);
    static_assert(Traits::checked_status);
    route_wave_body<Policy::value, Math, Traits, BlockRows, true>(logits, bias, ids, w, status, Rows, BlockRows{}, step);
}

template <unsigned Rows, class Policy, class Math, class Traits>
cudaError_t enqueue_route_wave_step(const float* logits, const float* bias, std::uint32_t* ids, float* w,
                                   unsigned* status, const exec::StepBlock* step, cudaStream_t stream) {
    static_assert(moe::validate(Policy::value) == nullptr, "route_wave_kernel: invalid policy");
    if (!step || !logits || !bias || !ids || !w || !status) return cudaErrorInvalidValue;
    constexpr auto shape = checked_route_launch(Rows);
    return cuda_core::resident_tail::launch_step(route_wave_step_entry<Rows, Policy, Math, Traits>,
        shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream,
        logits, bias, ids, w, status, step);
}
#endif

}  // namespace strix::moe_core
