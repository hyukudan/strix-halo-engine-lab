#pragma once
// EXACT screened greedy LM head, HIP kernels (gfx1151, wave32). Engine-neutral: rows / width / softcap / plane are
// arguments; nothing here names a model. The bound math and the plane builder are in core/screened_head.hpp, which
// also states the invariant. Five fixed launches, no host read between them (graph-capture safe):
//   1 prep     one block: nx = inflated ||x||_2, the FALLBACK flag (non-finite x or overflow guard), state reset
//   2 pass1    wave per row over the narrow plane: y_hat_i, e_i, U_i (stored), Lstar = max L_i (atomic)
//   3 compact  candidates i with G(U_i) >= G(Lstar) -> ids (wave-aggregated atomic); FALLBACK or too many -> ALL
//   4 pass2    the incumbent tight-row body (dense_linear::mapped_rows_kernel) on the candidate rows (or all rows)
//   5 pick     one block: G(y) and the incumbent first-max / finite-status rule over the candidates
// Cost of the fallback (non-finite x, nx * max A >= 1e37, more than `capacity` candidates): pass 1 is skipped when the
// flag is known at launch 2 (flag) or wasted (overflow of the candidate list), then pass 2 runs the incumbent GEMV on all
// rows with the fixed grid looping (4096 waves with the default grid, each ~49 rows for 200k rows: the incumbent's bytes,
// lower occupancy than its one-wave-per-block launch) and the pick folds all rows in one block (~200k G + compare per
// 256 lanes). The result is the incumbent's by construction.
// Lanes form (enqueue_screened_greedy_lanes, the shared screened_head_plan::Launch the CUDA bodies also take): several
// activation rows against the same head. Pass 1 reads the plane once per group of lanes. Prep, compact, pass 2 and pick
// run the one-row arithmetic on each lane's scratch, with a grid dimension assigning work to each lane.
#if defined(__HIPCC__)
#include "core/dense_linear.hpp"
#include "core/row_transforms.hpp"
#include "core/screened_head.hpp"
#include "core/screened_head_plan.hpp"
#include "core/streaming_weight_load.hpp"
#include "core/tiered_head_resident.hpp"
#include "strix/core/mtp_launchers.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/env_flags.hpp"
#include "strix/core/hip_greedy_output.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace strix::core::hip_screened_head {

using screened_head_plan::Grids;
using screened_head_plan::HeadSpec;
using screened_head_plan::kAllRows;
using screened_head_plan::kCompactThreads;
using screened_head_plan::kMaxWidth;
using screened_head_plan::kPass1Waves;
using screened_head_plan::PlaneView;
using screened_head_plan::ScratchLayout;
using screened_head_plan::scratch_layout;
using screened_head_plan::State;

// Order-preserving key of a finite or infinite float (larger value -> larger key); 0 is below every key.
__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000U) != 0U ? ~b : (b | 0x80000000U);
}
__device__ __forceinline__ float key_value(unsigned k) {
    return __uint_as_float((k & 0x80000000U) != 0U ? (k & 0x7fffffffU) : ~k);
}

// The incumbent post-transform: the same function row_transforms::Bf16Softcap applies.
__device__ __forceinline__ float head_transform(float y, float cap) { return row_transforms::bf16_softcap(y, cap); }

struct IdentityTransform {
    __device__ float operator()(float v) const { return v; }
};

// Outward bumps of an RN result by one ulp (the exact sum lies within half an ulp of it).
__device__ __forceinline__ float bump_up(float v) {
    unsigned b = __float_as_uint(v);
    if ((b & 0x7fffffffU) == 0U) return __uint_as_float(1U);
    if ((b & 0x7f800000U) == 0x7f800000U) return v;
    return __uint_as_float((b & 0x80000000U) != 0U ? b - 1U : b + 1U);
}
__device__ __forceinline__ float bump_down(float v) {
    unsigned b = __float_as_uint(v);
    if ((b & 0x7fffffffU) == 0U) return __uint_as_float(0x80000001U);
    if ((b & 0x7f800000U) == 0x7f800000U) return v;
    return __uint_as_float((b & 0x80000000U) != 0U ? b + 1U : b - 1U);
}

// ---- Post-transform traits of pass 1 (the screen's rule, core/screened_head.hpp) ----
// Monotone: the softcap screen above (pass 1 keeps y bounds, compact and pick apply G).
struct Monotone {
    static constexpr bool kMonotone = true;
};
// Unimodal: G(y) = LogitHinges(bf16(y)) proven unimodal at build time (screened_head::prove_unimodal, peak = its first
// maximum). Pass 1 keeps G bounds: upper[row] = Gmax, L* = max Gmin (screened_head.hpp states the proof); compact
// compares those values as they are; the pick applies G. G is the incumbent's own: dense_linear's BF16 store rounding
// (store_tight_rows_bf16), then row_transforms::LogitHinges without the mask.
struct UnimodalHinges {
    static constexpr bool kMonotone = false;
    float t0, t1, t2, t3, g0, g1, g2, g3, peak;
    __device__ __forceinline__ float operator()(float y) const {
        float v = attn::group_indexer::bf16_round(y);
        row_transforms::LogitHinges{&v, t0, t1, t2, t3, g0, g1, g2, g3, false}(0U);
        return v;
    }
    // Gmax / Gmin of the BF16 values in [bf16(lo), bf16(hi)]; false: outside the proven domain or NaN (fallback flag).
    __device__ __forceinline__ bool interval(float lo, float hi, float& gmax, float& gmin) const {
        const float a = attn::group_indexer::bf16_round(lo), b = attn::group_indexer::bf16_round(hi);
        if (!(fabsf(a) <= screened_head::kUnimodalDomain && fabsf(b) <= screened_head::kUnimodalDomain)) return false;
        const float ga = (*this)(a), gb = (*this)(b);
        gmax = (*this)(fminf(fmaxf(peak, a), b));
        gmin = fminf(ga, gb);
        return !(isnan(gmax) || isnan(ga) || isnan(gb));
    }
};

__device__ __forceinline__ void prep_body(const float* x, unsigned width, screened_head::Bound bound,
                                         float max_amplitude, State* state, unsigned* fold = nullptr) {
    __shared__ float partial[8];
    float s = 0.0F;
    for (unsigned k = threadIdx.x; k < width; k += 256U) s = __fmaf_rn(x[k], x[k], s);
    s = dense_linear::wave_sum32(s);
    if ((threadIdx.x & 31U) == 0U) partial[threadIdx.x / 32U] = s;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float t = 0.0F;
        for (unsigned w = 0; w < 8U; ++w) t = __fadd_rn(t, partial[w]);
        const float nx = __fsqrt_rn(__fmul_rn(__fadd_rn(t, bound.sum_abs), bound.sum_inflate));
        state->nx = nx;
        state->flag = __fmul_rn(nx, max_amplitude) < screened_head::kOverflowGuard ? 0U : 1U;  // NaN / inf -> 1
        state->count = 0U;
        state->lkey = 0U;
        if (fold) *fold = 0U;
    }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256) prep_kernel(
    const float* x, unsigned width, screened_head::Bound bound, float max_amplitude, State* state,
    unsigned* fold = nullptr) {
    prep_body(x, width, bound, max_amplitude, state, fold);
}

struct SampleBounds : Monotone {
    float* lower;
    unsigned* max_upper;
    float cap;
};

inline bool pass1_ilp2_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_SCREENED_HEAD_PASS1_ILP2", false);
    return enabled;
}

template <class Launch>
inline void dispatch_pass1(bool streaming, Launch launch) {
    if (pass1_ilp2_enabled()) {
        if (streaming) launch.template operator()<true, true>();
        else launch.template operator()<false, true>();
    } else {
        if (streaming) launch.template operator()<true, false>();
        else launch.template operator()<false, false>();
    }
}

// Pass 1 of one row (pass1_kernel: Monotone, pass1_unimodal_kernel: UnimodalHinges); only the per-row store differs.
template <unsigned Bits, class T, bool Streaming = false, bool Ilp2 = false>
__device__ __forceinline__ void pass1_body(PlaneView plane, const float* x, screened_head::Bound bound, State* state,
                                           float* upper, [[maybe_unused]] const T& t) {
    extern __shared__ float xs[];
    if (state->flag != 0U) return;  // uniform: the full head runs
    const unsigned wave = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    for (unsigned i = threadIdx.x; i < plane.width / 4U; i += blockDim.x)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const float nx = state->nx;
    const unsigned units = plane.width / screened_head::kUnit;
    float lmax = -__builtin_inff();
    [[maybe_unused]] float umax = -__builtin_inff();
    bool bad = false;
    // The shared pass-1 schedule (screened_head_plan): one lane is one group of one-row tiles.
    const auto map = screened_head_plan::pass1_map(blockIdx.x, gridDim.x, 1U);
    static_assert(screened_head_plan::pass1_tile_rows(1U) == 1U, "one lane: a warp carries one row");
    for (unsigned row = screened_head_plan::pass1_first_tile(map, wave); row < plane.rows;
         row += screened_head_plan::pass1_tile_step(map)) {
        const std::uint8_t* base = plane.data + std::size_t{row} * plane.row_bytes;
        const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(base + plane.scales_offset);
        float acc = 0.0F;
        struct SixBytes { std::uint8_t data[6]; };
        const auto load_unit = [&](unsigned u) {
            if constexpr (Bits == 6U) {
                SixBytes packed;
                if constexpr (Streaming) {
                    using U16 = std::uint16_t __attribute__((aligned(2), may_alias));
                    const auto* p6 = reinterpret_cast<const U16*>(base + 6U * u);
#pragma unroll
                    for (unsigned i = 0; i < 3U; ++i) {
                        const auto h = strix::core::load_weight<true>(p6 + i);
                        packed.data[2U * i] = static_cast<std::uint8_t>(h & 0xffU);
                        packed.data[2U * i + 1U] = static_cast<std::uint8_t>(h >> 8U);
                    }
                } else {
#pragma unroll
                    for (unsigned i = 0; i < 6U; ++i) packed.data[i] = base[6U * u + i];
                }
                return packed;
            } else if constexpr (Bits < 8U) {
                using Word = std::conditional_t<Bits == 2U, std::uint16_t, unsigned>;
                return strix::core::load_weight<Streaming>(reinterpret_cast<const Word*>(base + sizeof(Word) * u));
            } else {
                return strix::core::load_weight_u32x2<Streaming, 8U>(base + 8U * u);
            }
        };
        const auto accumulate = [&](unsigned u, auto word) {
            float inner = 0.0F;
            const float4 x0 = *reinterpret_cast<const float4*>(xs + 8U * u);
            const float4 x1 = *reinterpret_cast<const float4*>(xs + 8U * u + 4U);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            if constexpr (Bits == 6U) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j)
                    inner = __fmaf_rn(static_cast<float>(screened_head::six_bit_code(word.data, j)), xv[j], inner);
            } else if constexpr (Bits < 8U) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j)
                    inner = __fmaf_rn(static_cast<float>(screened_head::offset_binary_code(word, Bits, j)), xv[j], inner);
            } else {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const unsigned w32 = j < 4U ? word.x : word.y;
                    const int q = static_cast<int>(static_cast<std::int8_t>((w32 >> (8U * (j % 4U))) & 255U));
                    inner = __fmaf_rn(static_cast<float>(q), xv[j], inner);
                }
            }
            const float s = __uint_as_float(static_cast<unsigned>(strix::core::load_weight<Streaming>(scales + u / 4U)) << 16U);
            acc = __fmaf_rn(s, inner, acc);
        };
        // Expose two independent plane loads before decoding either. Keep one ordered
        // FMA chain, including the last unpaired unit of each lane.
        unsigned unit = lane;
        if constexpr (Ilp2) {
            for (; unit + 32U < units; unit += 64U) {
                const auto first = load_unit(unit);
                const auto second = load_unit(unit + 32U);
                accumulate(unit, first);
                accumulate(unit + 32U, second);
            }
        }
        for (; unit < units; unit += 32U) accumulate(unit, load_unit(unit));
        const float yhat = dense_linear::wave_sum32(acc);
        const float residual = strix::core::load_weight<Streaming>(plane.residual + row);
        const float amplitude = strix::core::load_weight<Streaming>(plane.amplitude + row);
        const float e = __fadd_rn(
            __fmul_rn(__fmul_rn(nx, __fadd_rn(residual, __fmul_rn(bound.gamma, amplitude))),
                      bound.margin),
            bound.abs_slack);
        const float hi = bump_up(__fadd_rn(yhat, e)), lo = bump_down(__fsub_rn(yhat, e));
        if constexpr (std::is_same_v<T, SampleBounds>) {
            if (lane == 0U) {
                const float a = weight::scalar_float::bf16_round(lo);
                const float l = head_transform(a, t.cap), u = head_transform(hi, t.cap);
                t.lower[row] = a;
                upper[row] = u;
                if (!(isfinite(l) && isfinite(u) && l <= u)) bad = true;
                lmax = fmaxf(lmax, l);
                umax = fmaxf(umax, u);
            }
        } else if constexpr (T::kMonotone) {
            if (lane == 0U) upper[row] = hi;
            if (!(isfinite(hi) && isfinite(lo))) bad = true; else lmax = fmaxf(lmax, lo);
        } else {
            float gmax = 0.0F, gmin = 0.0F;
            const bool ok = isfinite(hi) && isfinite(lo) && t.interval(lo, hi, gmax, gmin);
            if (lane == 0U) upper[row] = gmax;
            if (!ok) bad = true; else lmax = fmaxf(lmax, gmin);
        }
    }
    if (lane == 0U) {
        if constexpr (std::is_same_v<T, SampleBounds>) atomicMax(t.max_upper, order_key(umax));
        if (bad) atomicOr(&state->flag, 1U);
        if (lmax > -__builtin_inff()) atomicMax(&state->lkey, order_key(lmax));
    }
}
template <unsigned Bits, bool Streaming = false, bool Ilp2 = false>
__global__ void __launch_bounds__(kPass1Waves * 32U) pass1_kernel(PlaneView plane, const float* x,
                                                                  screened_head::Bound bound, State* state,
                                                                  float* upper) {
    pass1_body<Bits, Monotone, Streaming, Ilp2>(plane, x, bound, state, upper, Monotone{});
}
template <unsigned Bits, bool Streaming = false, bool Ilp2 = false>
__global__ void __launch_bounds__(kPass1Waves * 32U) pass1_unimodal_kernel(PlaneView plane, const float* x,
                                                                           screened_head::Bound bound, State* state,
                                                                           float* upper, UnimodalHinges t) {
    pass1_body<Bits, UnimodalHinges, Streaming, Ilp2>(plane, x, bound, state, upper, t);
}

// Compact: candidates i with g(upper[i]) >= g(L*). compact_kernel: g = the softcap (bounds on y); compact_g_kernel:
// g = identity (pass1_unimodal_kernel stored bounds on G).
template <class G>
__device__ __forceinline__ void compact_body(const float* upper, unsigned rows, G g, unsigned capacity, State* state,
                                             std::uint32_t* ids) {
    const bool flagged = state->flag != 0U;
    if (flagged) {
        if (blockIdx.x == 0U && threadIdx.x == 0U) state->count = kAllRows;
        return;
    }
    const float threshold = g(key_value(state->lkey));
    const unsigned lane = threadIdx.x % static_cast<unsigned>(warpSize);
    for (unsigned base = blockIdx.x * kCompactThreads; base < rows; base += gridDim.x * kCompactThreads) {
        const unsigned i = base + threadIdx.x;
        const bool hit = i < rows && g(upper[i]) >= threshold;
        const unsigned long long mask = __ballot(hit);
        if (mask == 0ULL) continue;
        const unsigned leader = static_cast<unsigned>(__ffsll(static_cast<long long>(mask))) - 1U;
        unsigned first = 0U;
        if (lane == leader) first = atomicAdd(&state->count, static_cast<unsigned>(__popcll(mask)));
        first = __shfl(first, static_cast<int>(leader));
        const unsigned slot = first + static_cast<unsigned>(__popcll(mask & ((1ULL << lane) - 1ULL)));
        if (hit && slot < capacity) ids[slot] = i;
    }
}

[[maybe_unused]] static __global__ void __launch_bounds__(kCompactThreads) compact_kernel(const float* upper, unsigned rows, float cap,
                                                                  unsigned capacity, State* state,
                                                                  std::uint32_t* ids) {
    compact_body(upper, rows, [cap](float v) { return head_transform(v, cap); }, capacity, state, ids);
}
[[maybe_unused]] static __global__ void __launch_bounds__(kCompactThreads) compact_g_kernel(const float* upper, unsigned rows, unsigned capacity,
                                                                    State* state, std::uint32_t* ids) {
    compact_body(upper, rows, [](float v) { return v; }, capacity, state, ids);
}

// Pick: the incumbent first-max / finite-status rule over g(y) of the candidates (g = the head's post-transform).
// Threads: the block size. argmax::choose is a total order on (key, token) with the bad flags OR-ed, so the reply does not
// depend on the strided split or the tree shape (the 128-thread fold below returns the 256-thread kernel's reply).
template <class G, unsigned Threads = 256U>
__device__ __forceinline__ void pick_body(const float* y, const std::uint32_t* ids, const State* state, unsigned rows,
                                          unsigned capacity, G g, HipGreedyRowsReply* reply) {
    __shared__ argmax::Partial values[Threads];
    const unsigned count = state->count;
    const bool all = count > capacity;
    const unsigned n = all ? rows : count;
    argmax::Partial best = argmax::empty();
    for (unsigned i = threadIdx.x; i < n; i += Threads)
        best = argmax::choose(best, argmax::load(g(y[i]), all ? i : ids[i]));
    best = argmax::block_argmax<Threads>(values, threadIdx.x, best);
    if (threadIdx.x == 0U) *reply = HipGreedyRowsReply{best.token, argmax::status(best)};
}
[[maybe_unused]] static __global__ void __launch_bounds__(256) pick_kernel(const float* y, const std::uint32_t* ids, const State* state,
                                                   unsigned rows, unsigned capacity, float cap,
                                                   HipGreedyRowsReply* reply) {
    pick_body(y, ids, state, rows, capacity, [cap](float v) { return head_transform(v, cap); }, reply);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256) pick_identity_kernel(const float* y, const std::uint32_t* ids,
                                                            const State* state, unsigned rows, unsigned capacity,
                                                            HipGreedyRowsReply* reply) {
    pick_body(y, ids, state, rows, capacity, IdentityTransform{}, reply);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256) pick_unimodal_kernel(const float* y, const std::uint32_t* ids,
                                                            const State* state, unsigned rows, unsigned capacity,
                                                            UnimodalHinges g, HipGreedyRowsReply* reply) {
    pick_body(y, ids, state, rows, capacity, g, reply);
}

// The monotone post-transform of pick_kernel as a functor (the fold below takes either trait by value).
struct SoftcapG {
    float cap;
    __device__ __forceinline__ float operator()(float v) const { return head_transform(v, cap); }
};

// Pass 2 (the incumbent dense_linear::mapped_rows_body, unchanged) with the pick as its last-block epilogue: every block
// releases its y stores and counts itself in; the last block acquires them and runs pick_body on the same y / ids /
// state (128 threads: the same reply, see pick_body). `fold` is zero before the launch (prep_kernel resets it) and the
// last block returns it to zero, so a captured graph replays the node unchanged. One launch instead of two.
template <class G, bool Streaming = false>
__global__ void __launch_bounds__(128) pass2_pick_kernel(dense_linear::View w, const float* x, float* y,
                                                         dense_linear::MappedRows m, const State* state, unsigned rows,
                                                         unsigned capacity, G g, HipGreedyRowsReply* reply,
                                                         unsigned* fold) {
    dense_linear::mapped_rows_body<weight_decode::Format::bf16, Streaming>(w, x, y, m);
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(fold, 1U) == gridDim.x - 1U ? 1U : 0U;
    __syncthreads();
    if (last == 0U) return;
    __threadfence();
    if (threadIdx.x == 0U) *fold = 0U;
    pick_body<G, 128U>(y, m.ids, state, rows, capacity, g, reply);
}

// Q8_0 pass-2 + pick fold (same structure, Q8_0 mapped_rows_body for the incumbent).
template <class G, bool Streaming = false>
__global__ void __launch_bounds__(128) pass2_pick_q8_kernel(dense_linear::View w, const float* x, float* y,
                                                             dense_linear::MappedRows m, const State* state, unsigned rows,
                                                             unsigned capacity, G g, HipGreedyRowsReply* reply,
                                                             unsigned* fold) {
    dense_linear::mapped_rows_body<weight_decode::Format::q8_0, Streaming>(w, x, y, m);
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(fold, 1U) == gridDim.x - 1U ? 1U : 0U;
    __syncthreads();
    if (last == 0U) return;
    __threadfence();
    if (threadIdx.x == 0U) *fold = 0U;
    pick_body<G, 128U>(y, m.ids, state, rows, capacity, g, reply);
}

// Default on (EXACT: the same reply bits by construction). STRIX_SCREENED_HEAD_PICK_FOLD=0 keeps the separate pick launch.
// The folded pick runs on the pass-2 block (128 threads, the separate pick used 256): on the rare overflow path
// (count > capacity, scan of all rows) it is slower, with the same bits.
inline bool pick_fold_enabled() {
    static const bool enabled = env_flag_default_on("STRIX_SCREENED_HEAD_PICK_FOLD");
    return enabled;
}

namespace candidates = screened_head_candidates;

template <candidates::Format Format, bool Tiled = false>
__global__ void __launch_bounds__(screened_head_plan::kPackedPass2Threads) packed_pass2_kernel(HeadSpec head,
    const float* x, unsigned stride, float* y,
    const State* state, const std::uint32_t* ids, unsigned capacity, std::size_t y_stride, std::size_t ids_stride) {
    const std::size_t row = blockIdx.y;
    candidates::rescore<Format, Tiled>(head.candidates, head.width, head.rows, capacity, x + row * stride,
        y + row * y_stride, ids + row * ids_stride, state[row].count,
        [](float value) { return dense_linear::wave_sum32(value); }, [](float value) { return value; });
}

inline void launch_packed_pass2(HeadSpec head, const float* x, unsigned stride, float* y, const State* state,
    const std::uint32_t* ids, unsigned capacity, std::size_t y_stride, std::size_t ids_stride, dim3 grid,
    hipStream_t stream) {
    using enum candidates::Format;
    const auto kernel = head.candidates.format == int8_row ? packed_pass2_kernel<int8_row> :
        head.candidates.tiled ? packed_pass2_kernel<q6p32, true> : packed_pass2_kernel<q6p32>;
    kernel<<<grid, screened_head_plan::kPackedPass2Threads, 0, stream>>>(head, x, stride, y, state, ids, capacity, y_stride,
        ids_stride);
}

// The five launches. x: FP32 [width], 16-byte aligned (the incumbent's requirement too). scratch: scratch_layout bytes,
// device. device_reply: device-visible HipGreedyRowsReply (e.g. the mapped pinned reply of ResidentGreedy).
// unimodal: the post-transform is these proven hinges instead of head.softcap (pass 1 / compact / pick of that trait).
// softcap == 0 (identity): monotone screen with no post-transform (argmax of raw FP32 logits).
// Keep the generic LM head's 256 FP32 leaves and reduction tree for both
// compact candidates and overflow. The BF16 activation has been widened exactly.
[[maybe_unused]] static __global__ __launch_bounds__(256) void pass2_q6k_kernel(
                                 const std::uint8_t* weights, unsigned width, unsigned rows,
                                 const float* x, float* y, dense_linear::MappedRows mapped) {
    const unsigned count = *mapped.count;
    const bool all = count > mapped.capacity;
    __shared__ float scratch[256];
    for (unsigned o = blockIdx.x; o < (all ? rows : count); o += gridDim.x) {
        const unsigned row = all ? o : mapped.ids[o];
#define GEMV_TREE_THREADS 256U
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH width
#define GEMV_TREE_ACTIVATION(f) x[f]
#define GEMV_TREE_WEIGHT(f) hip_ggml::element<hip_ggml::type_q6_k>(weights, width, row, f)
#include "core/gemv_tree.inc"
        if (threadIdx.x == 0U) y[o] = scratch[0];
    }
}

// Q8_0 binding: head.q8_data non-null selects mapped_rows<q8_0> for pass-2; head.weights may be null.
inline hipError_t enqueue_screened_greedy(const PlaneView& plane, const screened_head::Bound& bound,
                                          const HeadSpec& head, const float* x, std::uint8_t* scratch,
                                          unsigned capacity, HipGreedyRowsReply* device_reply, hipStream_t stream,
                                          const Grids& grids = {}, const UnimodalHinges* unimodal = nullptr) {
    if (!device_reply || (head.q6k_data && unimodal) || !screened_head_plan::launch_args_valid(plane, bound, head, x, scratch, capacity, grids))
        return hipErrorInvalidValue;
    const auto layout = scratch_layout(head.rows, capacity);
    auto* state = reinterpret_cast<State*>(scratch);
    auto* ids = reinterpret_cast<std::uint32_t*>(scratch + layout.ids);
    auto* upper = reinterpret_cast<float*>(scratch + layout.upper);
    auto* y = reinterpret_cast<float*>(scratch + layout.y);
    static_assert(scratch_layout(1U, 1U).ids >= sizeof(State) + sizeof(unsigned));
    const bool identity = !(head.softcap > 0.0F) && !unimodal;
    const bool q8 = head.q8_data != nullptr && head.candidates.format == candidates::Format::none;
    const bool fold_pick = !head.q6k_data && head.candidates.format == candidates::Format::none && pick_fold_enabled();
    auto* fold = fold_pick ? reinterpret_cast<unsigned*>(scratch + sizeof(State)) : nullptr;
    const bool stream_weights = strix::core::mall_stream_weights_enabled();
    prep_kernel<<<1, 256, 0, stream>>>(x, head.width, bound, plane.max_amplitude, state, fold);
    const std::size_t lds = std::size_t{head.width} * sizeof(float);
    screened_head::dispatch_plane_bits(plane.bits, [&]<unsigned Bits> {
        dispatch_pass1(stream_weights, [&]<bool Streaming, bool Ilp2> {
            if (unimodal) {
                pass1_unimodal_kernel<Bits, Streaming, Ilp2><<<grids.pass1, kPass1Waves * 32U, lds, stream>>>(
                    plane, x, bound, state, upper, *unimodal);
                compact_g_kernel<<<grids.compact, kCompactThreads, 0, stream>>>(upper, head.rows, capacity, state, ids);
            } else if (identity) {
                pass1_kernel<Bits, Streaming, Ilp2><<<grids.pass1, kPass1Waves * 32U, lds, stream>>>(plane, x, bound, state, upper);
                compact_g_kernel<<<grids.compact, kCompactThreads, 0, stream>>>(upper, head.rows, capacity, state, ids);
            } else {
                pass1_kernel<Bits, Streaming, Ilp2><<<grids.pass1, kPass1Waves * 32U, lds, stream>>>(plane, x, bound, state, upper);
                compact_kernel<<<grids.compact, kCompactThreads, 0, stream>>>(upper, head.rows, head.softcap, capacity, state, ids);
            }
        });
    });
    // Build the view for the incumbent's pass-2 body.
    const dense_linear::View view = q8
        ? dense_linear::View{head.q8_data, head.width, head.rows, head.q8_row_bytes}
        : dense_linear::View{reinterpret_cast<const std::uint8_t*>(head.weights), head.width, head.rows,
                             std::size_t{head.width} * sizeof(std::uint16_t)};
    const bool stream_pass2 = stream_weights && (q8 || dense_linear::bf16_streaming_aligned(view));
    if (fold_pick) {
        const dense_linear::MappedRows mapped{ids, &state->count, capacity};
        const auto run_fold = [&]<bool Streaming>() {
            if (unimodal) {
                pass2_pick_kernel<UnimodalHinges, Streaming><<<grids.pass2, 128, 0, stream>>>(
                    view, x, y, mapped, state, head.rows, capacity, *unimodal, device_reply, fold);
            } else if (q8 && identity) {
                pass2_pick_q8_kernel<IdentityTransform, Streaming><<<grids.pass2, 128, 0, stream>>>(
                    view, x, y, mapped, state, head.rows, capacity, IdentityTransform{}, device_reply, fold);
            } else if (q8) {
                pass2_pick_q8_kernel<SoftcapG, Streaming><<<grids.pass2, 128, 0, stream>>>(
                    view, x, y, mapped, state, head.rows, capacity, SoftcapG{head.softcap}, device_reply, fold);
            } else if (identity) {
                pass2_pick_kernel<IdentityTransform, Streaming><<<grids.pass2, 128, 0, stream>>>(
                    view, x, y, mapped, state, head.rows, capacity, IdentityTransform{}, device_reply, fold);
            } else {
                pass2_pick_kernel<SoftcapG, Streaming><<<grids.pass2, 128, 0, stream>>>(
                    view, x, y, mapped, state, head.rows, capacity, SoftcapG{head.softcap}, device_reply, fold);
            }
        };
        if (stream_pass2) run_fold.template operator()<true>();
        else run_fold.template operator()<false>();
        return hipGetLastError();
    }
    if (head.q6k_data) {
        pass2_q6k_kernel<<<grids.pass2, 256, 0, stream>>>(head.q6k_data, head.width, head.rows, x, y,
            dense_linear::MappedRows{ids, &state->count, capacity});
    } else if (head.candidates.format != candidates::Format::none) {
        launch_packed_pass2(head, x, 0U, y, state, ids, capacity, 0U, 0U, dim3(grids.pass2), stream);
    } else if (q8) {
        if (stream_pass2)
            dense_linear::mapped_rows_kernel<weight_decode::Format::q8_0, true><<<grids.pass2, 128, 0, stream>>>(
                view, x, y, dense_linear::MappedRows{ids, &state->count, capacity});
        else
            dense_linear::mapped_rows_kernel<weight_decode::Format::q8_0, false><<<grids.pass2, 128, 0, stream>>>(
                view, x, y, dense_linear::MappedRows{ids, &state->count, capacity});
    } else {
        if (stream_pass2)
            dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, true><<<grids.pass2, 128, 0, stream>>>(
                view, x, y, dense_linear::MappedRows{ids, &state->count, capacity});
        else
            dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, false><<<grids.pass2, 128, 0, stream>>>(
                view, x, y, dense_linear::MappedRows{ids, &state->count, capacity});
    }
    if (unimodal)
        pick_unimodal_kernel<<<1, 256, 0, stream>>>(y, ids, state, head.rows, capacity, *unimodal, device_reply);
    else if (identity)
        pick_identity_kernel<<<1, 256, 0, stream>>>(y, ids, state, head.rows, capacity, device_reply);
    else
        pick_kernel<<<1, 256, 0, stream>>>(y, ids, state, head.rows, capacity, head.softcap, device_reply);
    return hipGetLastError();
}

// Waves per block of the lanes pass 1. A group's activations take Lanes * width * 4 bytes of shared memory per block
// (36,864 B for four lanes at width 2,304), so blocks of kPass1Waves would leave one 8-wave block per compute unit and
// the plane stream latency-bound; one 32-wave block per such footprint keeps the waves of the one-row form.
inline constexpr unsigned kLanesWaves = 32U;

// ---- Lanes: several activation rows against one head (verify rows, cohort lanes), screened_head_plan::Launch. ----
// Pass 1 of a group of Lanes lanes: blockIdx.x serves lanes [x * Lanes, min(lanes, (x + 1) * Lanes)); blockIdx.y
// walks the plane rows. Groups are the fastest grid dimension so blocks reading the same plane rows can share
// those reads through the cache. Their activations live in xs ([Lanes][width]). Each plane row is loaded and
// decoded once for the group; every lane keeps its own
// FMA chain in pass1_kernel's order, so its upper[], its bound flag and its L* are the ones the one-row launch computes on
// that lane. A lane whose prep raised the fallback flag is skipped (its compact runs every row, as in the one-row form).
template <unsigned Bits, unsigned Lanes, class T, bool Streaming = false>
__device__ __forceinline__ void pass1_lanes_body(PlaneView plane, const float* x, unsigned lanes, unsigned x_stride,
                                                 screened_head::Bound bound, State* state, float* upper,
                                                 unsigned upper_stride, [[maybe_unused]] const T& t) {
    extern __shared__ float xs[];
    const unsigned first = blockIdx.x * Lanes;
    const unsigned live = lanes - first < Lanes ? lanes - first : Lanes;
    bool on[Lanes];
    float nx[Lanes];
    bool any = false;
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) {
        on[l] = l < live && state[first + l].flag == 0U;
        nx[l] = on[l] ? state[first + l].nx : 0.0F;
        any = any || on[l];
    }
    if (!any) return;  // uniform: every lane of this block row runs the full head
    const unsigned wave = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned quads = plane.width / 4U;
    for (unsigned i = threadIdx.x; i < Lanes * quads; i += blockDim.x) {
        const unsigned l = i / quads, q = i % quads;
        reinterpret_cast<float4*>(xs)[i] =
            l < live ? reinterpret_cast<const float4*>(x + std::size_t{first + l} * x_stride)[q]
                     : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
    __syncthreads();
    const unsigned units = plane.width / screened_head::kUnit;
    float lmax[Lanes];
    bool bad[Lanes];
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) {
        lmax[l] = -__builtin_inff();
        bad[l] = false;
    }
    for (unsigned row = blockIdx.y * kLanesWaves + wave; row < plane.rows; row += gridDim.y * kLanesWaves) {
        const std::uint8_t* base = plane.data + std::size_t{row} * plane.row_bytes;
        const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(base + plane.scales_offset);
        float acc[Lanes];
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) acc[l] = 0.0F;
        for (unsigned u = lane; u < units; u += 32U) {
            float q[8];
            if constexpr (Bits == 6U) {
                if constexpr (Streaming) {
                    using U16 = std::uint16_t __attribute__((aligned(2), may_alias));
                    const auto* p6 = reinterpret_cast<const U16*>(base + 6U * u);
                    const std::uint16_t h0 = strix::core::load_weight<true>(p6);
                    const std::uint16_t h1 = strix::core::load_weight<true>(p6 + 1U);
                    const std::uint16_t h2 = strix::core::load_weight<true>(p6 + 2U);
                    const std::uint8_t grp[6] = {
                        static_cast<std::uint8_t>(h0 & 0xffU), static_cast<std::uint8_t>(h0 >> 8U),
                        static_cast<std::uint8_t>(h1 & 0xffU), static_cast<std::uint8_t>(h1 >> 8U),
                        static_cast<std::uint8_t>(h2 & 0xffU), static_cast<std::uint8_t>(h2 >> 8U)};
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        q[j] = static_cast<float>(screened_head::six_bit_code(grp, j));
                } else {
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        q[j] = static_cast<float>(screened_head::six_bit_code(base, 8U * u + j));
                }
            } else if constexpr (Bits < 8U) {
                using Word = std::conditional_t<Bits == 2U, std::uint16_t, unsigned>;
                const unsigned word = strix::core::load_weight<Streaming>(
                    reinterpret_cast<const Word*>(base + sizeof(Word) * u));
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) q[j] = static_cast<float>(screened_head::offset_binary_code(word, Bits, j));
            } else {
                const uint2 word = strix::core::load_weight_u32x2<Streaming, 8U>(base + 8U * u);
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const unsigned w32 = j < 4U ? word.x : word.y;
                    q[j] = static_cast<float>(static_cast<int>(static_cast<std::int8_t>((w32 >> (8U * (j % 4U))) & 255U)));
                }
            }
            const float s = __uint_as_float(static_cast<unsigned>(strix::core::load_weight<Streaming>(scales + u / 4U)) << 16U);
#pragma unroll
            for (unsigned l = 0; l < Lanes; ++l) {
                // float4 indexing keeps the 16-byte alignment visible (128-bit shared loads, as in pass1_kernel).
                const float4* xl = reinterpret_cast<const float4*>(xs) + l * quads + 2U * u;
                const float4 x0 = xl[0];
                const float4 x1 = xl[1];
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float inner = 0.0F;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) inner = __fmaf_rn(q[j], xv[j], inner);
                acc[l] = __fmaf_rn(s, inner, acc[l]);
            }
        }
        const float slack = __fmul_rn(bound.gamma, strix::core::load_weight<Streaming>(plane.amplitude + row));
        const float residual = strix::core::load_weight<Streaming>(plane.residual + row);
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) {
            const float yhat = dense_linear::wave_sum32(acc[l]);
            const float e = __fadd_rn(__fmul_rn(__fmul_rn(nx[l], __fadd_rn(residual, slack)), bound.margin),
                                      bound.abs_slack);
            const float hi = bump_up(__fadd_rn(yhat, e)), lo = bump_down(__fsub_rn(yhat, e));
            if (!on[l]) continue;
            if constexpr (T::kMonotone) {
                if (lane == 0U) upper[std::size_t{first + l} * upper_stride + row] = hi;
                if (!(isfinite(hi) && isfinite(lo))) bad[l] = true; else lmax[l] = fmaxf(lmax[l], lo);
            } else {
                float gmax = 0.0F, gmin = 0.0F;
                const bool ok = isfinite(hi) && isfinite(lo) && t.interval(lo, hi, gmax, gmin);
                if (lane == 0U) upper[std::size_t{first + l} * upper_stride + row] = gmax;
                if (!ok) bad[l] = true; else lmax[l] = fmaxf(lmax[l], gmin);
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) {
            if (!on[l]) continue;
            if (bad[l]) atomicOr(&state[first + l].flag, 1U);
            if (lmax[l] > -__builtin_inff()) atomicMax(&state[first + l].lkey, order_key(lmax[l]));
        }
    }
}
template <unsigned Bits, unsigned Lanes, bool Streaming = false>
__global__ void __launch_bounds__(kLanesWaves * 32U) pass1_lanes_kernel(PlaneView plane, const float* x, unsigned lanes,
                                                                        unsigned x_stride, screened_head::Bound bound,
                                                                        State* state, float* upper, unsigned upper_stride) {
    pass1_lanes_body<Bits, Lanes, Monotone, Streaming>(plane, x, lanes, x_stride, bound, state, upper, upper_stride, Monotone{});
}
template <unsigned Bits, unsigned Lanes, bool Streaming = false>
__global__ void __launch_bounds__(kLanesWaves * 32U)
    pass1_lanes_unimodal_kernel(PlaneView plane, const float* x, unsigned lanes, unsigned x_stride,
                                screened_head::Bound bound, State* state, float* upper, unsigned upper_stride,
                                UnimodalHinges t) {
    pass1_lanes_body<Bits, Lanes, UnimodalHinges, Streaming>(plane, x, lanes, x_stride, bound, state, upper, upper_stride, t);
}

// Shared memory per block of this device (pass 1 stages pass1_lanes * width floats).
inline std::size_t shared_limit(int device = 0) {
    int bytes = 0;
    if (hipDeviceGetAttribute(&bytes, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess || bytes <= 0)
        return 32U * 1024U;
    return static_cast<std::size_t>(bytes);
}

// Lanes per pass-1 block row for this device (screened_head_plan::pass1_lanes against its shared-memory limit).
inline unsigned pass1_lanes(unsigned width, unsigned lanes, int device = 0) {
    return screened_head_plan::pass1_lanes(width, lanes, shared_limit(device));
}

struct SoftcapTransform {
    float cap;
    __device__ float operator()(float v) const { return head_transform(v, cap); }
};

[[maybe_unused]] static __global__ void __launch_bounds__(256) prep_lanes_kernel(
    const float* x, unsigned width, screened_head::Bound bound, float max_amplitude, State* state, unsigned x_stride) {
    const std::size_t lane = blockIdx.x;
    prep_body(x + lane * x_stride, width, bound, max_amplitude, state + lane);
}

template <class G>
__global__ void __launch_bounds__(kCompactThreads) compact_lanes_kernel(
    const float* upper, unsigned rows, unsigned capacity, State* state, std::uint32_t* ids,
    screened_head_plan::LanesLayout layout, G g) {
    const std::size_t lane = blockIdx.y;
    compact_body(upper + lane * layout.upper_stride, rows, g, capacity, state + lane, ids + lane * layout.ids_stride);
}

template <bool Streaming = false>
__global__ void __launch_bounds__(128) rescore_lanes_kernel(
    dense_linear::View view, const float* x, unsigned x_stride, float* y, const State* state,
    const std::uint32_t* ids, unsigned capacity, screened_head_plan::LanesLayout layout) {
    const std::size_t lane = blockIdx.y;
    dense_linear::mapped_rows_body<weight_decode::Format::bf16, Streaming>(
        view, x + lane * x_stride, y + lane * layout.y_stride, {ids + lane * layout.ids_stride, &state[lane].count, capacity});
}

template <bool Streaming = false>
__global__ void __launch_bounds__(128) rescore_lanes_q8_kernel(
    dense_linear::View view, const float* x, unsigned x_stride, float* y, const State* state,
    const std::uint32_t* ids, unsigned capacity, screened_head_plan::LanesLayout layout) {
    const std::size_t lane = blockIdx.y;
    dense_linear::mapped_rows_body<weight_decode::Format::q8_0, Streaming>(
        view, x + lane * x_stride, y + lane * layout.y_stride, {ids + lane * layout.ids_stride, &state[lane].count, capacity});
}

template <class G>
__global__ void __launch_bounds__(256) pick_lanes_kernel(
    const float* y, const std::uint32_t* ids, const State* state, unsigned rows, unsigned capacity,
    screened_head_plan::LanesLayout layout, G g, HipGreedyRowsReply* replies) {
    const std::size_t lane = blockIdx.x;
    pick_body(y + lane * layout.y_stride, ids + lane * layout.ids_stride, state + lane, rows, capacity, g, replies + lane);
}

// The lanes form of the shared plan: lane l screens x + l * x_stride into device_replies[l] (device-visible, `lanes`
// entries) with the same token and status as enqueue_screened_greedy on that row alone. Scratch: plan::lanes_layout.
// Pass 1 reads the plane once per group of a.pass1_lanes lanes (pass1_lanes_kernel; a group of one is pass1_kernel);
// the other stages use the one-row arithmetic on each lane's part of the scratch. One lane uses enqueue_screened_greedy.
// The runner-up trait has no HIP body yet (rejected).
// unimodal: as in enqueue_screened_greedy (the hinge trait instead of a.head.softcap).
inline hipError_t enqueue_screened_greedy_lanes(const screened_head_plan::Launch& a, HipGreedyRowsReply* device_replies,
                                                hipStream_t stream, const UnimodalHinges* unimodal = nullptr,
                                                bool batched = false) {
    if (!device_replies || a.runner_up || !screened_head_plan::launch_valid(a)) return hipErrorInvalidValue;
    if (a.lanes == 1U)
        return enqueue_screened_greedy(a.plane, a.bound, a.head, a.x, a.scratch, a.capacity, device_replies, stream,
                                       a.grids, unimodal);
    const auto layout = screened_head_plan::lanes_layout(a.head.rows, a.capacity, a.lanes);
    auto* state = reinterpret_cast<State*>(a.scratch);
    auto* ids = reinterpret_cast<std::uint32_t*>(a.scratch + layout.ids);
    auto* upper = reinterpret_cast<float*>(a.scratch + layout.upper);
    auto* y = reinterpret_cast<float*>(a.scratch + layout.y);
    const auto lane_x = [&](unsigned l) { return a.x + std::size_t{l} * a.x_stride; };
    if (batched)
        prep_lanes_kernel<<<a.lanes, 256, 0, stream>>>(a.x, a.head.width, a.bound, a.plane.max_amplitude, state, a.x_stride);
    else
        for (unsigned l = 0; l < a.lanes; ++l)
            prep_kernel<<<1, 256, 0, stream>>>(lane_x(l), a.head.width, a.bound, a.plane.max_amplitude, state + l);
    const bool stream_weights = strix::core::mall_stream_weights_enabled();
    const unsigned per = a.pass1_lanes;
    if (per == 1U) {
        const std::size_t lds = std::size_t{a.head.width} * sizeof(float);
        for (unsigned l = 0; l < a.lanes; ++l) {
            float* lane_upper = upper + std::size_t{l} * layout.upper_stride;
            screened_head::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
                dispatch_pass1(stream_weights, [&]<bool Streaming, bool Ilp2> {
                    if (unimodal)
                        pass1_unimodal_kernel<Bits, Streaming, Ilp2><<<a.grids.pass1, kPass1Waves * 32U, lds, stream>>>(
                            a.plane, lane_x(l), a.bound, state + l, lane_upper, *unimodal);
                    else
                        pass1_kernel<Bits, Streaming, Ilp2><<<a.grids.pass1, kPass1Waves * 32U, lds, stream>>>(
                            a.plane, lane_x(l), a.bound, state + l, lane_upper);
                });
            });
        }
    } else {
        // The same waves in flight as the one-row launch: grids.pass1 blocks of kPass1Waves -> blocks of kLanesWaves.
        const unsigned blocks = std::max(1U, a.grids.pass1 * kPass1Waves / kLanesWaves);
        const unsigned groups = screened_head_plan::pass1_groups(a.lanes, per);
        const dim3 grid(groups, blocks);
        const std::size_t lds = std::size_t{per} * a.head.width * sizeof(float);
        const auto stride = static_cast<unsigned>(layout.upper_stride);
        // Only stream non-temporally when a single group reads the plane once; multiple groups share rows in MALL.
        const bool stream_plane = stream_weights && groups == 1U;
        const auto run = [&](auto kernel) {
            kernel<<<grid, kLanesWaves * 32U, lds, stream>>>(a.plane, a.x, a.lanes, a.x_stride, a.bound, state, upper,
                                                             stride);
        };
        const auto run_unimodal = [&](auto kernel) {
            kernel<<<grid, kLanesWaves * 32U, lds, stream>>>(a.plane, a.x, a.lanes, a.x_stride, a.bound, state, upper,
                                                             stride, *unimodal);
        };
        screened_head::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
            const auto dispatch = [&]<bool Streaming>() {
                if (unimodal) {
                    if (per == 2U) run_unimodal(pass1_lanes_unimodal_kernel<Bits, 2U, Streaming>);
                    else if (per == 4U) run_unimodal(pass1_lanes_unimodal_kernel<Bits, 4U, Streaming>);
                    else run_unimodal(pass1_lanes_unimodal_kernel<Bits, 8U, Streaming>);
                } else {
                    if (per == 2U) run(pass1_lanes_kernel<Bits, 2U, Streaming>);
                    else if (per == 4U) run(pass1_lanes_kernel<Bits, 4U, Streaming>);
                    else run(pass1_lanes_kernel<Bits, 8U, Streaming>);
                }
            };
            if (stream_plane) dispatch.template operator()<true>();
            else dispatch.template operator()<false>();
        });
    }
    const bool identity = !(a.head.softcap > 0.0F) && !unimodal;
    const bool q8 = a.head.q8_data != nullptr && a.head.candidates.format == candidates::Format::none;
    const dense_linear::View view = q8
        ? dense_linear::View{a.head.q8_data, a.head.width, a.head.rows, a.head.q8_row_bytes}
        : dense_linear::View{reinterpret_cast<const std::uint8_t*>(a.head.weights), a.head.width, a.head.rows,
                             std::size_t{a.head.width} * sizeof(std::uint16_t)};
    const bool stream_pass2 = stream_weights && (q8 || dense_linear::bf16_streaming_aligned(view));
    if (batched) {
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        const auto compact = screened_head_plan::compact_grid(a).grid<dim3>();
        const auto pass2 = screened_head_plan::pass2_grid(a).grid<dim3>();
        const SoftcapTransform softcap{a.head.softcap};
        if (unimodal || identity)
            compact_lanes_kernel<<<compact, kCompactThreads, 0, stream>>>(
                upper, a.head.rows, a.capacity, state, ids, layout, IdentityTransform{});
        else
            compact_lanes_kernel<<<compact, kCompactThreads, 0, stream>>>(
                upper, a.head.rows, a.capacity, state, ids, layout, softcap);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        if (a.head.candidates.format != candidates::Format::none)
            launch_packed_pass2(a.head, a.x, a.x_stride, y, state, ids, a.capacity,
                layout.y_stride, layout.ids_stride, pass2, stream);
        else if (q8) {
            if (stream_pass2)
                rescore_lanes_q8_kernel<true><<<pass2, 128, 0, stream>>>(view, a.x, a.x_stride, y, state, ids, a.capacity, layout);
            else
                rescore_lanes_q8_kernel<false><<<pass2, 128, 0, stream>>>(view, a.x, a.x_stride, y, state, ids, a.capacity, layout);
        } else {
            if (stream_pass2)
                rescore_lanes_kernel<true><<<pass2, 128, 0, stream>>>(view, a.x, a.x_stride, y, state, ids, a.capacity, layout);
            else
                rescore_lanes_kernel<false><<<pass2, 128, 0, stream>>>(view, a.x, a.x_stride, y, state, ids, a.capacity, layout);
        }
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        if (unimodal)
            pick_lanes_kernel<<<a.lanes, 256, 0, stream>>>(
                y, ids, state, a.head.rows, a.capacity, layout, *unimodal, device_replies);
        else if (identity)
            pick_lanes_kernel<<<a.lanes, 256, 0, stream>>>(
                y, ids, state, a.head.rows, a.capacity, layout, IdentityTransform{}, device_replies);
        else
            pick_lanes_kernel<<<a.lanes, 256, 0, stream>>>(
                y, ids, state, a.head.rows, a.capacity, layout, softcap, device_replies);
        return hipGetLastError();
    }
    for (unsigned l = 0; l < a.lanes; ++l) {
        std::uint32_t* lane_ids = ids + std::size_t{l} * layout.ids_stride;
        float* lane_y = y + std::size_t{l} * layout.y_stride;
        float* lane_upper = upper + std::size_t{l} * layout.upper_stride;
        if (unimodal)
            compact_g_kernel<<<a.grids.compact, kCompactThreads, 0, stream>>>(lane_upper, a.head.rows, a.capacity,
                                                                             state + l, lane_ids);
        else if (identity)
            compact_g_kernel<<<a.grids.compact, kCompactThreads, 0, stream>>>(lane_upper, a.head.rows, a.capacity,
                                                                             state + l, lane_ids);
        else
            compact_kernel<<<a.grids.compact, kCompactThreads, 0, stream>>>(lane_upper, a.head.rows, a.head.softcap,
                                                                           a.capacity, state + l, lane_ids);
        if (a.head.candidates.format != candidates::Format::none)
            launch_packed_pass2(a.head, lane_x(l), 0U, lane_y, state + l, lane_ids, a.capacity,
                0U, 0U, dim3(a.grids.pass2), stream);
        else if (q8) {
            if (stream_pass2)
                dense_linear::mapped_rows_kernel<weight_decode::Format::q8_0, true><<<a.grids.pass2, 128, 0, stream>>>(
                    view, lane_x(l), lane_y, dense_linear::MappedRows{lane_ids, &state[l].count, a.capacity});
            else
                dense_linear::mapped_rows_kernel<weight_decode::Format::q8_0, false><<<a.grids.pass2, 128, 0, stream>>>(
                    view, lane_x(l), lane_y, dense_linear::MappedRows{lane_ids, &state[l].count, a.capacity});
        } else {
            if (stream_pass2)
                dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, true><<<a.grids.pass2, 128, 0, stream>>>(
                    view, lane_x(l), lane_y, dense_linear::MappedRows{lane_ids, &state[l].count, a.capacity});
            else
                dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, false><<<a.grids.pass2, 128, 0, stream>>>(
                    view, lane_x(l), lane_y, dense_linear::MappedRows{lane_ids, &state[l].count, a.capacity});
        }
        if (unimodal)
            pick_unimodal_kernel<<<1, 256, 0, stream>>>(lane_y, lane_ids, state + l, a.head.rows, a.capacity, *unimodal,
                                                        device_replies + l);
        else if (identity)
            pick_identity_kernel<<<1, 256, 0, stream>>>(lane_y, lane_ids, state + l, a.head.rows, a.capacity,
                                                        device_replies + l);
        else
            pick_kernel<<<1, 256, 0, stream>>>(lane_y, lane_ids, state + l, a.head.rows, a.capacity, a.head.softcap,
                                               device_replies + l);
    }
    return hipGetLastError();
}

// ---- Rescore trait (screened_head_plan::RescoreLaunch): exact rows for the largest approximate scores. ----
// Launches (blockIdx.y = lane for every launch but pass 2): clear, digit 1 histogram, digit 1 select, digit 2 histogram,
// digit 2 select, compact, pass 2 (the incumbent mapped_rows_kernel per lane, as in the lanes form above), scatter.
// The histograms count integers, so the threshold and the selected set never depend on the block / atomic order; the
// compacted order of the ids may, and nothing reads it but the scatter, which writes each id's own score.
using screened_head_plan::kRescoreBins;
using screened_head_plan::RescoreState;
inline constexpr unsigned kRescoreThreads = 256U;
inline constexpr unsigned kRescoreBinsPerThread = kRescoreBins / kRescoreThreads;
static_assert(kRescoreBinsPerThread == 16U, "16 bins per select thread");

template <unsigned Digit>
__device__ __forceinline__ void rescore_hist_body(const float* scores, unsigned pitch, unsigned rows,
                                                  const RescoreState* states, unsigned* hist, std::size_t hist_stride) {
    __shared__ unsigned counts[kRescoreBins];
    const unsigned lane = blockIdx.y;
    const float* s = scores + std::size_t{lane} * pitch;
    unsigned* h = hist + std::size_t{lane} * hist_stride + (Digit == 1U ? 0U : kRescoreBins);
    const unsigned first = Digit == 1U ? 0U : states[lane].digit;
    for (unsigned b = threadIdx.x; b < kRescoreBins; b += kRescoreThreads) counts[b] = 0U;
    __syncthreads();
    for (unsigned i = blockIdx.x * kRescoreThreads + threadIdx.x; i < rows; i += gridDim.x * kRescoreThreads) {
        const unsigned key = screened_head_plan::rescore_order_key_bits(__float_as_uint(s[i]));
        if (Digit == 1U) atomicAdd(&counts[key >> 20U], 1U);
        else if ((key >> 20U) == first) atomicAdd(&counts[(key >> 8U) & (kRescoreBins - 1U)], 1U);
    }
    __syncthreads();
    for (unsigned b = threadIdx.x; b < kRescoreBins; b += kRescoreThreads)
        if (counts[b] != 0U) atomicAdd(&h[b], counts[b]);
}
template <unsigned Digit>
__global__ void __launch_bounds__(kRescoreThreads) rescore_hist_kernel(const float* scores, unsigned pitch,
                                                                       unsigned rows, const RescoreState* states,
                                                                       unsigned* hist, std::size_t hist_stride) {
    rescore_hist_body<Digit>(scores, pitch, rows, states, hist, hist_stride);
}

// One block per lane: the largest bin whose suffix count (bins >= it) reaches the rank still needed; none -> the
// threshold falls to 0 (every row: the lane has fewer rows than k). Thread t owns bins [16 t, 16 t + 16).
template <unsigned Digit>
__device__ __forceinline__ void rescore_select_body(RescoreState* states, const unsigned* hist, std::size_t hist_stride,
                                                    unsigned k, unsigned lane) {
    __shared__ unsigned suffix[kRescoreThreads + 1U];
    __shared__ unsigned found;
    RescoreState& st = states[lane];
    const unsigned* h = hist + std::size_t{lane} * hist_stride + (Digit == 1U ? 0U : kRescoreBins);
    const unsigned need = Digit == 1U ? k : st.need;
    const unsigned t = threadIdx.x;
    unsigned own[kRescoreBinsPerThread];
    unsigned sum = 0U;
#pragma unroll
    for (unsigned j = 0; j < kRescoreBinsPerThread; ++j) {
        own[j] = h[t * kRescoreBinsPerThread + j];
        sum += own[j];
    }
    suffix[t] = sum;
    if (t == 0U) {
        suffix[kRescoreThreads] = 0U;
        found = 0U;
    }
    __syncthreads();
    if (t == 0U)  // suffix[u] = count of bins >= 16 u (integer sums: no order question)
        for (unsigned u = kRescoreThreads; u-- > 0U;) suffix[u] += suffix[u + 1U];
    __syncthreads();
    // The one owner of the answer: its range holds the bin where the suffix count first reaches `need` (need >= 1).
    if (need != 0U && suffix[t] >= need && suffix[t + 1U] < need) {
        unsigned above = suffix[t + 1U];
        unsigned bin = t * kRescoreBinsPerThread;
        bool done = false;
#pragma unroll
        for (int j = static_cast<int>(kRescoreBinsPerThread) - 1; j >= 0; --j) {
            if (done) continue;
            if (above + own[j] >= need) {
                bin = t * kRescoreBinsPerThread + static_cast<unsigned>(j);
                done = true;
            } else {
                above += own[j];
            }
        }
        found = 1U;
        if (Digit == 1U) {
            st.digit = bin;
            st.need = need - above;
        } else {
            st.key = (st.digit << 20U) | (bin << 8U);
        }
    }
    __syncthreads();
    if (t == 0U && found == 0U) {  // fewer than `need` rows: select every row
        if (Digit == 1U) {
            st.digit = 0U;
            st.need = 0U;
        } else {
            st.key = 0U;
        }
    }
}
template <unsigned Digit>
__global__ void __launch_bounds__(kRescoreThreads) rescore_select_kernel(RescoreState* states, const unsigned* hist,
                                                                         std::size_t hist_stride, unsigned k) {
    rescore_select_body<Digit>(states, hist, hist_stride, k, blockIdx.x);
}

// The digit's histogram with its select as the last-block epilogue of each lane (blockIdx.y): every block releases its
// bin adds and counts itself in done[lane][Digit - 1]; the lane's last block acquires them and runs rescore_select_body,
// the select kernel's integer arithmetic on the complete histogram. The counters lie in the cleared prefix (zeroed by
// every enqueue), so a captured graph replays the node unchanged. One launch instead of two per digit.
template <unsigned Digit>
__global__ void __launch_bounds__(kRescoreThreads) rescore_hist_select_kernel(const float* scores, unsigned pitch,
                                                                              unsigned rows, RescoreState* states,
                                                                              unsigned* hist, std::size_t hist_stride,
                                                                              unsigned* done, unsigned k) {
    rescore_hist_body<Digit>(scores, pitch, rows, states, hist, hist_stride);
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(&done[screened_head_plan::kRescoreDoneWords * blockIdx.y + (Digit - 1U)], 1U) == gridDim.x - 1U ? 1U : 0U;
    __syncthreads();
    if (last == 0U) return;
    __threadfence();
    rescore_select_body<Digit>(states, hist, hist_stride, k, blockIdx.y);
}

// One deterministic BF16 plane per activation. The histogram ranks the
// rounded inputs of the monotone softcap, so G(kth) is kth(G). No FAST
// approximate scores participate in the draw.
template <unsigned Bits>
__global__ void __launch_bounds__(kPass1Waves * 32U) sample_bounds_kernel(
    PlaneView plane, const float* x, screened_head::Bound bound, State* state, float* upper, SampleBounds bounds) {
    pass1_body<Bits, SampleBounds>(plane, x, bound, state, upper, bounds);
}

static __global__ void __launch_bounds__(kCompactThreads) sample_compact_kernel(
    const float* upper, unsigned rows, unsigned capacity, State* state, unsigned* ids,
    const unsigned* max_upper, const RescoreState* radix, float cap, double temperature, double cutoff, bool ranked) {
    const float kth = head_transform(__uint_as_float(screened_head_plan::sampled_lower_bits(radix->key)), cap);
    const auto floor = screened_head_plan::sample_floor(key_value(state->lkey), key_value(*max_upper),
                                                       kth, temperature, cutoff, ranked);
    // compact_body compares g(U) >= g(max_lower). The maximum is always
    // retained, so this binary transform sets its threshold to exactly one.
    compact_body(upper, rows, [=](float u) { return floor.keeps(u) ? 1.0F : 0.0F; }, capacity, state, ids);
}

// Preserve id/logit pairs in compact order. The sampler orders by token id
// before summation. On overflow mapped_rows already wrote the full row.
static __global__ void sample_finish_kernel(float* y, unsigned* ids, const State* state, unsigned rows,
                                            unsigned capacity, float cap, unsigned* count) {
    const bool all = state->count > capacity;
    const unsigned n = all ? rows : state->count;
    if (blockIdx.x == 0U && threadIdx.x == 0U) *count = n;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (all) ids[i] = i;
        y[i] = head_transform(y[i], cap);
    }
}

// Use only with a full-radius plan_resident plane and exclusive sample_layout
// scratch. The returned device views live until scratch reuse. Pure top-p
// retains all cutoff-eligible rows, falling back to dense on capacity overflow.
inline hipError_t enqueue_screened_sample(const screened_head_plan::Launch& a, std::size_t scratch_bytes,
                                          const TokenSamplingPolicy& policy,
                                          screened_head_plan::SampleCandidates& out, hipStream_t stream) {
    namespace plan = screened_head_plan;
    out = {};
    const auto& h = a.head;
    const auto layout = plan::sample_layout(h.rows);
    const auto mode = plan::mode(policy);
    if (!plan::sampled_enabled() || mode == plan::Mode::Argmax ||
        (mode == plan::Mode::TopK && !policy.top_k) ||
        !(policy.temperature > 0 && policy.temperature <= kMaxSamplingTemperature &&
          policy.top_p > 0 && policy.top_p <= 1 && policy.min_p >= 0 && policy.min_p < 1) ||
        !plan::launch_valid(a) || a.lanes != 1U || a.runner_up || !a.plane.data || !a.plane.residual ||
        !a.plane.amplitude || h.q8_data || h.candidates.format != screened_head_candidates::Format::none ||
        !plan::shape_supported(h.weights, h.rows, h.width, h.softcap, a.plane.bits) ||
        layout.bytes > scratch_bytes || a.capacity > plan::kCapacity)
        return hipErrorInvalidValue;

    const auto& r = layout.radix;
    auto* radix = reinterpret_cast<RescoreState*>(a.scratch);
    auto* hist = reinterpret_cast<unsigned*>(a.scratch + r.hist);
    auto* done = reinterpret_cast<unsigned*>(a.scratch + r.done);
    auto* ids = reinterpret_cast<unsigned*>(a.scratch + r.ids);
    auto* lower = reinterpret_cast<float*>(a.scratch + r.y);
    auto* upper = reinterpret_cast<float*>(a.scratch + layout.upper);
    auto* state = reinterpret_cast<State*>(a.scratch + layout.state);
    auto* max_upper = reinterpret_cast<unsigned*>(a.scratch + layout.state + sizeof(State));
    const bool ranked = policy.top_k && policy.top_k < h.rows;
    const unsigned blocks = plan::rescore_blocks(h.rows);
    if (auto e = hipMemsetAsync(a.scratch, 0, r.cleared, stream); e != hipSuccess) return e;
    // A failed prep may skip the plane entirely. Digit launches still run.
    if (ranked) {
        if (auto e = hipMemsetAsync(lower, 0, h.rows * sizeof(float), stream); e != hipSuccess) return e;
    }
    prep_kernel<<<1, 256, 0, stream>>>(a.x, h.width, a.bound, a.plane.max_amplitude, state, max_upper);
    if (auto e = hipGetLastError(); e != hipSuccess) return e;
    screened_head::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
        sample_bounds_kernel<Bits><<<a.grids.pass1, kPass1Waves * 32U, h.width * sizeof(float), stream>>>(
            a.plane, a.x, a.bound, state, upper, SampleBounds{{}, lower, max_upper, h.softcap});
    });
    if (auto e = hipGetLastError(); e != hipSuccess) return e;
    if (ranked) {
        rescore_hist_select_kernel<1U><<<blocks, kRescoreThreads, 0, stream>>>(
            lower, h.rows, h.rows, radix, hist, r.hist_stride, done, policy.top_k);
        if (auto e = hipGetLastError(); e != hipSuccess) return e;
        rescore_hist_select_kernel<2U><<<blocks, kRescoreThreads, 0, stream>>>(
            lower, h.rows, h.rows, radix, hist, r.hist_stride, done, policy.top_k);
        if (auto e = hipGetLastError(); e != hipSuccess) return e;
    }
    sample_compact_kernel<<<blocks, kCompactThreads, 0, stream>>>(
        upper, h.rows, a.capacity, state, ids, max_upper, radix, h.softcap,
        policy.temperature, token_sampling_logit_cutoff(policy), ranked);
    if (auto e = hipGetLastError(); e != hipSuccess) return e;
    const dense_linear::View view{reinterpret_cast<const std::uint8_t*>(h.weights), h.width, h.rows,
                                  std::size_t{h.width} * sizeof(std::uint16_t)};
    dense_linear::mapped_rows_kernel<weight_decode::Format::bf16><<<a.grids.pass2, 128, 0, stream>>>(
        view, a.x, lower, dense_linear::MappedRows{ids, &state->count, a.capacity});
    if (auto e = hipGetLastError(); e != hipSuccess) return e;
    sample_finish_kernel<<<blocks, 256, 0, stream>>>(lower, ids, state, h.rows, a.capacity, h.softcap, &radix->count);
    if (auto e = hipGetLastError(); e != hipSuccess) return e;
    out = {ids, lower, &radix->count};
    return hipSuccess;
}

// Default on (EXACT: integer histograms and selects, the same state). STRIX_HEAD_RESCORE_SELECT_FOLD=0 keeps the
// separate select launches.
inline bool rescore_select_fold_enabled() {
    static const bool enabled = env_flag_default_on("STRIX_HEAD_RESCORE_SELECT_FOLD");
    return enabled;
}

[[maybe_unused]] static __global__ void __launch_bounds__(kRescoreThreads) rescore_compact_kernel(const float* scores, unsigned pitch,
                                                                          unsigned rows, RescoreState* states,
                                                                          std::uint32_t* ids, std::size_t ids_stride,
                                                                          unsigned capacity) {
    const unsigned l = blockIdx.y;
    const float* s = scores + std::size_t{l} * pitch;
    RescoreState& st = states[l];
    std::uint32_t* lane_ids = ids + std::size_t{l} * ids_stride;
    const unsigned threshold = st.key;
    const unsigned lane = threadIdx.x % static_cast<unsigned>(warpSize);
    for (unsigned base = blockIdx.x * kRescoreThreads; base < rows; base += gridDim.x * kRescoreThreads) {
        const unsigned i = base + threadIdx.x;
        const bool hit = i < rows && screened_head_plan::rescore_order_key_bits(__float_as_uint(s[i])) >= threshold;
        const unsigned long long mask = __ballot(hit);
        if (mask == 0ULL) continue;
        const unsigned leader = static_cast<unsigned>(__ffsll(static_cast<long long>(mask))) - 1U;
        unsigned first = 0U;
        if (lane == leader) first = atomicAdd(&st.count, static_cast<unsigned>(__popcll(mask)));
        first = __shfl(first, static_cast<int>(leader));
        const unsigned slot = first + static_cast<unsigned>(__popcll(mask & ((1ULL << lane) - 1ULL)));
        if (hit && slot < capacity) lane_ids[slot] = i;
    }
}

// Writes the recomputed rows back: output o of pass 2 is row ids[o] (or row o when the count overflowed: every row).
[[maybe_unused]] static __global__ void __launch_bounds__(kRescoreThreads) rescore_scatter_kernel(float* scores, unsigned pitch, unsigned rows,
                                                                          const RescoreState* states,
                                                                          const std::uint32_t* ids,
                                                                          std::size_t ids_stride, const float* y,
                                                                          std::size_t y_stride, unsigned capacity,
                                                                          float cap) {
    const unsigned l = blockIdx.y;
    const unsigned count = states[l].count;
    const bool all = count > capacity;
    const unsigned n = all ? rows : count;
    float* s = scores + std::size_t{l} * pitch;
    const std::uint32_t* lane_ids = ids + std::size_t{l} * ids_stride;
    const float* lane_y = y + std::size_t{l} * y_stride;
    for (unsigned o = blockIdx.x * kRescoreThreads + threadIdx.x; o < n; o += gridDim.x * kRescoreThreads)
        s[all ? o : lane_ids[o]] = head_transform(lane_y[o], cap);
}

// Pass 2 of one lane (the incumbent dense_linear::mapped_rows_body, unchanged) with that lane's scatter as its last-block
// epilogue: every block releases its y stores and counts itself in `fold` (the lane's third cleared counter); the last
// block acquires them and writes rescore_scatter_kernel's values (head_transform of the same y) to the same score rows.
// Each id is written by one thread (distinct ids, or o itself on the all-rows path), so the bits do not depend on the
// split. One launch per lane instead of the lanes' pass 2 plus one scatter launch.
template <bool Streaming = false>
__global__ void __launch_bounds__(screened_head_plan::kRescorePass2Threads) rescore_pass2_scatter_kernel(
    dense_linear::View w, const float* x, float* y, dense_linear::MappedRows m, float* scores, unsigned rows, float cap,
    unsigned* fold) {
    dense_linear::mapped_rows_body<weight_decode::Format::bf16, Streaming>(w, x, y, m);
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(fold, 1U) == gridDim.x - 1U ? 1U : 0U;
    __syncthreads();
    if (last == 0U) return;
    __threadfence();
    const unsigned count = *m.count;
    const bool all = count > m.capacity;
    const unsigned n = all ? rows : count;
    for (unsigned o = threadIdx.x; o < n; o += blockDim.x) scores[all ? o : m.ids[o]] = head_transform(y[o], cap);
}

// Default on (EXACT: the scatter's values and rows by construction). STRIX_HEAD_RESCORE_SCATTER_FOLD=0 keeps the separate
// scatter launch.
inline bool rescore_scatter_fold_enabled() {
    static const bool enabled = env_flag_default_on("STRIX_HEAD_RESCORE_SCATTER_FOLD");
    return enabled;
}

// The rescore trait on `a.lanes` rows of approximate scores (screened_head_plan.hpp states the selection rule). Graph
// capture safe: one memset node and fixed grids, no host read.
inline hipError_t enqueue_rescore_rows(const screened_head_plan::RescoreLaunch& a, hipStream_t stream) {
    if (!screened_head_plan::rescore_launch_valid(a)) return hipErrorInvalidValue;
    const auto layout = screened_head_plan::rescore_layout(a.head.rows, a.capacity, a.lanes);
    auto* states = reinterpret_cast<RescoreState*>(a.scratch);
    auto* hist = reinterpret_cast<unsigned*>(a.scratch + layout.hist);
    auto* ids = reinterpret_cast<std::uint32_t*>(a.scratch + layout.ids);
    auto* y = reinterpret_cast<float*>(a.scratch + layout.y);
    if (const auto e = hipMemsetAsync(a.scratch, 0, layout.cleared, stream); e != hipSuccess) return e;
    const dim3 grid(screened_head_plan::rescore_blocks(a.head.rows), a.lanes);
    if (rescore_select_fold_enabled()) {
        auto* done = reinterpret_cast<unsigned*>(a.scratch + layout.done);
        rescore_hist_select_kernel<1U><<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states,
                                                                             hist, layout.hist_stride, done, a.k);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        rescore_hist_select_kernel<2U><<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states,
                                                                             hist, layout.hist_stride, done, a.k);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    } else {
        rescore_hist_kernel<1U><<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states, hist,
                                                                      layout.hist_stride);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        rescore_select_kernel<1U><<<a.lanes, kRescoreThreads, 0, stream>>>(states, hist, layout.hist_stride, a.k);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        rescore_hist_kernel<2U><<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states, hist,
                                                                      layout.hist_stride);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        rescore_select_kernel<2U><<<a.lanes, kRescoreThreads, 0, stream>>>(states, hist, layout.hist_stride, a.k);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    }
    rescore_compact_kernel<<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states, ids,
                                                                 layout.ids_stride, a.capacity);
    if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    const dense_linear::View view{reinterpret_cast<const std::uint8_t*>(a.head.weights), a.head.width, a.head.rows,
                                  std::size_t{a.head.width} * sizeof(std::uint16_t)};
    const bool stream_weights =
        strix::core::mall_stream_weights_enabled() && dense_linear::bf16_streaming_aligned(view);
    if (rescore_scatter_fold_enabled()) {
        auto* done = reinterpret_cast<unsigned*>(a.scratch + layout.done);
        for (unsigned l = 0; l < a.lanes; ++l) {
            if (stream_weights)
                rescore_pass2_scatter_kernel<true><<<a.pass2_blocks, screened_head_plan::kRescorePass2Threads, 0, stream>>>(
                    view, a.x + std::size_t{l} * a.x_stride, y + std::size_t{l} * layout.y_stride,
                    dense_linear::MappedRows{ids + std::size_t{l} * layout.ids_stride, &states[l].count, a.capacity},
                    a.scores + std::size_t{l} * a.pitch, a.head.rows, a.head.softcap,
                    done + screened_head_plan::kRescoreDoneWords * l + 2U);
            else
                rescore_pass2_scatter_kernel<false><<<a.pass2_blocks, screened_head_plan::kRescorePass2Threads, 0, stream>>>(
                    view, a.x + std::size_t{l} * a.x_stride, y + std::size_t{l} * layout.y_stride,
                    dense_linear::MappedRows{ids + std::size_t{l} * layout.ids_stride, &states[l].count, a.capacity},
                    a.scores + std::size_t{l} * a.pitch, a.head.rows, a.head.softcap,
                    done + screened_head_plan::kRescoreDoneWords * l + 2U);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        }
        return hipSuccess;
    }
    for (unsigned l = 0; l < a.lanes; ++l) {
        if (stream_weights)
            dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, true>
                <<<a.pass2_blocks, screened_head_plan::kRescorePass2Threads, 0, stream>>>(
                view, a.x + std::size_t{l} * a.x_stride, y + std::size_t{l} * layout.y_stride,
                dense_linear::MappedRows{ids + std::size_t{l} * layout.ids_stride, &states[l].count, a.capacity});
        else
            dense_linear::mapped_rows_kernel<weight_decode::Format::bf16, false>
                <<<a.pass2_blocks, screened_head_plan::kRescorePass2Threads, 0, stream>>>(
                view, a.x + std::size_t{l} * a.x_stride, y + std::size_t{l} * layout.y_stride,
                dense_linear::MappedRows{ids + std::size_t{l} * layout.ids_stride, &states[l].count, a.capacity});
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    }
    rescore_scatter_kernel<<<grid, kRescoreThreads, 0, stream>>>(a.scores, a.pitch, a.head.rows, states, ids,
                                                                 layout.ids_stride, y, layout.y_stride, a.capacity,
                                                                 a.head.softcap);
    return hipGetLastError();
}

// Off switch of every binding (STRIX_SCREENED_HEAD=0): core/screened_head_plan.hpp.
using screened_head_plan::enabled;

// The prefetch launcher walks a tight Q8_0 image. A registered replacement
// can change the arithmetic even if the manifest still describes Q8_0.
inline bool tiered_prefetch_supported(const void* weights, std::uint64_t bytes, unsigned width, unsigned rows) {
    const auto pitch = tiered_head::native_bytes(tiered_head::Format::q8_0, width);
    return pitch && rows && bytes == pitch * rows && plain_q8_head_rows(weights, width, rows);
}

// Device memory of the resident bindings below (one hipMalloc each, freed with the binding).
namespace resident_memory {
struct Free {
    void operator()(void* p) const noexcept { (void)hipFree(p); }
};
using Device = std::unique_ptr<void, Free>;
inline void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(std::string("screened head: ") + hipGetErrorString(status));
}
inline Device allocate(std::size_t bytes) {
    void* p = nullptr;
    check(hipMalloc(&p, bytes));
    return Device(p);
}
inline Device upload(const void* host, std::size_t bytes) {
    auto device = allocate(bytes);
    check(hipMemcpy(device.get(), host, bytes, hipMemcpyHostToDevice));
    return device;
}
}  // namespace resident_memory

// Immutable device plane buffers (narrow codes + per-row residual/amplitude norms) shared across
// ResidentScreen instances bound to the same device weight buffer, shape, dtype, and bit-width.
// Per-instance scratch remains private to each ResidentScreen so concurrent slots/streams never alias.
enum class ScreenedPlaneDtype : std::uint8_t {
    bf16 = 0,
    q8_0 = 1,
    packed_int8 = 2,
    packed_q6p32 = 3,
    packed_q6p32_tiled = 4,
    q6_k = 5,
};

struct ScreenedPlaneKey {
    int device = 0;
    std::uintptr_t weights_ptr = 0;
    std::uintptr_t scales_ptr = 0;
    std::size_t row_bytes = 0;
    unsigned rows = 0;
    unsigned width = 0;
    unsigned bits = 0;
    ScreenedPlaneDtype dtype = ScreenedPlaneDtype::bf16;

    bool operator<(const ScreenedPlaneKey& other) const noexcept {
        return std::tie(device, weights_ptr, scales_ptr, row_bytes, rows, width, bits, dtype) <
               std::tie(other.device, other.weights_ptr, other.scales_ptr, other.row_bytes,
                        other.rows, other.width, other.bits, other.dtype);
    }
};

struct ScreenedPlaneBuffers {
    resident_memory::Device data;
    resident_memory::Device residual;
    resident_memory::Device amplitude;
    PlaneView view{};
    screened_head::Bound bound{};
    std::size_t plane_bytes = 0;
};

// Weak-reference cache of immutable ScreenedPlaneBuffers: when the last ResidentScreen holding a
// plane is destroyed, its VRAM is freed immediately and the cache entry expires automatically, so
// a subsequent weight allocation reused at the same address never observes stale plane data.
class ScreenedPlaneCache {
public:
    std::shared_ptr<const ScreenedPlaneBuffers> lookup(const ScreenedPlaneKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(key);
        if (it == entries_.end()) return {};
        if (auto shared = it->second.lock()) return shared;
        entries_.erase(it);
        return {};
    }

    std::shared_ptr<const ScreenedPlaneBuffers> insert_or_get(const ScreenedPlaneKey& key,
                                                              std::shared_ptr<const ScreenedPlaneBuffers> buffers) {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.expired()) it = entries_.erase(it);
            else ++it;
        }
        const auto it = entries_.find(key);
        if (it != entries_.end()) {
            if (auto existing = it->second.lock()) return existing;
        }
        entries_[key] = buffers;
        return buffers;
    }

    void evict(const void* device_weights) noexcept {
        const auto addr = reinterpret_cast<std::uintptr_t>(device_weights);
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.expired() || it->first.weights_ptr == addr || it->first.scales_ptr == addr)
                it = entries_.erase(it);
            else
                ++it;
        }
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        entries_.clear();
    }

private:
    std::mutex mu_;
    std::map<ScreenedPlaneKey, std::weak_ptr<const ScreenedPlaneBuffers>> entries_;
};

inline ScreenedPlaneCache& screened_plane_cache() {
    static ScreenedPlaneCache cache;
    return cache;
}

inline void evict_screened_plane(const void* device_weights) noexcept {
    screened_plane_cache().evict(device_weights);
}

inline void clear_screened_plane_cache() noexcept {
    screened_plane_cache().clear();
}

// On UMA (integrated == 1), avoid a redundant large host vector copy when the weight allocation is
// already host-accessible (pinned/mapped host memory or managed memory). For raw hipMalloc device
// pointers or interior pointers whose hostPointer base differs, return nullptr and keep the safe
// hipMemcpyAsync D2H path.
inline const void* direct_host_view_if_uma(const void* device_ptr, int device) noexcept {
    if (device_ptr == nullptr) return nullptr;
    int integrated = 0;
    if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device) != hipSuccess || integrated == 0)
        return nullptr;
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, device_ptr) != hipSuccess) {
        static_cast<void>(hipGetLastError());
        return nullptr;
    }
    if (attr.type == hipMemoryTypeHost && attr.hostPointer != nullptr && attr.devicePointer == device_ptr)
        return attr.hostPointer;
    if (attr.isManaged) return device_ptr;
    return nullptr;
}

// The resident screen of one BF16 softcap head: shared immutable device plane + per-row norms, and
// per-instance scratch. Built once per unique weight buffer (cached via weak_ptr in ScreenedPlaneCache)
// and shared across slots/windows; engine-neutral. Device bytes: the plane (rows * plane row_bytes,
// 0.53 x the BF16 head at 8 bits) + 8 B per row of norms + scratch_layout(rows, capacity).
// Plane width: screened_head_plan::plane_bits. On synthetic Gaussian rows the 4-bit bound keeps nearly every row (CPU
// test: 1200 of 1200, peaked cos 0.15 1175 of 1500), but on the real inkling2 head (K 2304, 201024 rows, gfx1151) the
// one-row 4-bit pass 2 runs 7.3 us vs 5.7 us at 8 bits (no capacity fallback) while pass 1 drops 2181 -> 1801 us.
class ResidentScreen {
public:
    static constexpr unsigned kCapacity = screened_head_plan::kCapacity;

    // Returns an empty screen (usable() false) when the shape is unsupported or a weight is non-finite: the caller keeps
    // the full head. softcap == 0 selects identity (argmax of raw FP32 logits); softcap > 0 applies bf16_softcap.
    // max_lanes: the most activation rows one enqueue_lanes call screens (1..kMaxLanes); the scratch holds that many
    // lanes (plan::lanes_layout, ~1.7 MB per lane at a 200k-row head). One lane keeps the one-row scratch.
    ResidentScreen(const std::uint16_t* device_weights, unsigned rows, unsigned width, float softcap,
                   hipStream_t stream, unsigned bits = 8U, unsigned max_lanes = 1U) {
        if (!screened_head_plan::head_shape_supported(device_weights, rows, width, bits)) return;
        if (softcap != 0.0F && !(softcap > 0.0F && std::isfinite(softcap))) return;
        build(device_weights, rows, width, softcap, stream, bits, max_lanes);
    }
    // The unimodal hinge screen (G = LogitHinges(bf16(y)), screened_head.hpp): usable() false as above, or when
    // screened_head::prove_unimodal rejects the hinges. enqueue / enqueue_lanes then run the unimodal trait.
    ResidentScreen(const std::uint16_t* device_weights, unsigned rows, unsigned width,
                   const screened_head::HingeTransform& hinges, hipStream_t stream, unsigned bits = 8U,
                   unsigned max_lanes = 1U) {
        if (!screened_head_plan::head_shape_supported(device_weights, rows, width, bits)) return;
        const auto proof = screened_head::prove_unimodal(hinges);
        if (!proof.unimodal) return;
        unimodal_ = UnimodalHinges{hinges.t0, hinges.t1, hinges.t2, hinges.t3, hinges.g0,
                                   hinges.g1, hinges.g2, hinges.g3, proof.peak};
        build(device_weights, rows, width, 0.0F, stream, bits, max_lanes);
    }

    // Resident GGUF rows. Q6_K supports only the single-row identity transform.
    // softcap == 0 selects identity transform (no post-transform monotone proof needed).
    ResidentScreen(const std::uint8_t* data, std::size_t stride, unsigned rows, unsigned width,
                   float softcap, hipStream_t stream, unsigned bits = screened_head_plan::kQ8PlaneBits,
                   unsigned max_lanes = 1U, tiered_head::Order order = tiered_head::Order::dense16,
                   bool q6k = false) {
        if (!screened_head_plan::head_shape_supported(data, rows, width, bits)) return;
        if (softcap != 0.0F && !(softcap > 0.0F && std::isfinite(softcap))) return;
        if (max_lanes == 0U || max_lanes > screened_head_plan::kMaxLanes) return;
        if (q6k && (width % 256U || stride != width / 256U * 210U || max_lanes != 1U || softcap != 0.0F)) return;
        if ((!q6k && (width % 32U || stride < width / 32U * 34U)) ||
            stride > std::numeric_limits<std::size_t>::max() / rows) return;
        const std::size_t total = std::size_t{rows} * stride;
        int device = 0;
        check(hipGetDevice(&device));
        if (const auto opt = tiered_head::resolve(); opt.enabled) {
            if (q6k) return;
            const auto* direct = static_cast<const std::uint8_t*>(direct_host_view_if_uma(data, device));
            std::vector<std::uint8_t> host;
            if (direct) {
                check(hipStreamSynchronize(stream));
            } else {
                host.resize(total);
                check(hipMemcpyAsync(host.data(), data, total, hipMemcpyDefault, stream));
                check(hipStreamSynchronize(stream));
            }
            const std::span<const std::uint8_t> view{direct ? direct : host.data(), total};
            tiered_ = tiered_head::Resident::build(
                {rows, width, tiered_head::Format::q8_0, stride, order, softcap},
                data, view, max_lanes, stream, opt);
            if (tiered_) max_lanes_ = max_lanes;
            return;  // A declined plane leaves the caller on its exact native order.
        }
        if (order != tiered_head::Order::dense16) return;
        HeadSpec head{};
        head.rows = rows;
        head.width = width;
        head.softcap = softcap;
        if (q6k) head.q6k_data = data;
        else {
            head.q8_data = data;
            head.q8_row_bytes = stride;
        }
        const ScreenedPlaneKey key{device, reinterpret_cast<std::uintptr_t>(data), 0U, stride,
                                   rows, width, bits, q6k ? ScreenedPlaneDtype::q6_k : ScreenedPlaneDtype::q8_0};
        if (auto cached = screened_plane_cache().lookup(key)) {
            bind_plane(std::move(cached), head, max_lanes, device);
            return;
        }
        const auto* direct = static_cast<const std::uint8_t*>(direct_host_view_if_uma(data, device));
        std::vector<std::uint8_t> host;
        if (direct) {
            check(hipStreamSynchronize(stream));
        } else {
            host.resize(total);
            check(hipMemcpyAsync(host.data(), data, total, hipMemcpyDefault, stream));
            check(hipStreamSynchronize(stream));
        }
        const auto build = q6k ? screened_head_plan::plan_resident_q6k : screened_head_plan::plan_resident_q8;
        const auto plan = build(
            direct ? direct : host.data(), stride, rows, width, bits);
        host = {};
        if (!plan.usable) return;
        auto buffers = screened_plane_cache().insert_or_get(key, upload_plane(plan, rows, width));
        bind_plane(std::move(buffers), head, max_lanes, device);
    }

    ResidentScreen(candidates::View candidates, unsigned rows, unsigned width, float softcap,
                   hipStream_t stream, unsigned max_lanes) {
        namespace plan = screened_head_plan;
        if (!hip_screened_head::candidates::valid(candidates, width) ||
            !plan::shape_supported(candidates.data, rows, width, softcap, plan::kPackedPlaneBits) ||
            max_lanes == 0U || max_lanes > plan::kMaxLanes) return;
        int device = 0;
        check(hipGetDevice(&device));
        const auto dtype = candidates.format == candidates::Format::int8_row
                               ? ScreenedPlaneDtype::packed_int8
                               : (candidates.tiled ? ScreenedPlaneDtype::packed_q6p32_tiled
                                                   : ScreenedPlaneDtype::packed_q6p32);
        const ScreenedPlaneKey key{device,
                                   reinterpret_cast<std::uintptr_t>(candidates.data),
                                   reinterpret_cast<std::uintptr_t>(candidates.scales),
                                   candidates::row_bytes(candidates.format, width),
                                   rows,
                                   width,
                                   plan::kPackedPlaneBits,
                                   dtype};
        const HeadSpec head{nullptr, rows, width, softcap, candidates};
        if (auto cached = screened_plane_cache().lookup(key)) {
            bind_plane(std::move(cached), head, max_lanes, device);
            return;
        }
        check(hipStreamSynchronize(stream));
        const auto built = plan::read_packed_resident(candidates, rows, width, [](void* dst, const void* src, std::size_t n) {
            check(hipMemcpy(dst, src, n, hipMemcpyDeviceToHost));
        });
        if (!built.usable) return;
        auto buffers = screened_plane_cache().insert_or_get(key, upload_plane(built, rows, width));
        bind_plane(std::move(buffers), head, max_lanes, device);
    }

    [[nodiscard]] bool usable() const noexcept { return tiered_ || (plane_ != nullptr && scratch_ != nullptr); }
    [[nodiscard]] const tiered_head::Resident* tiered() const noexcept { return tiered_.get(); }
    [[nodiscard]] const std::shared_ptr<const ScreenedPlaneBuffers>& plane_buffers() const noexcept { return plane_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return tiered_ ? tiered_->device_bytes() : (plane_ ? plane_->plane_bytes : 0U) + scratch_bytes_;
    }
    [[nodiscard]] bool unimodal() const noexcept { return unimodal_.has_value(); }
    // After a non-tiered single-row enqueue, before scratch is reused.
    hipError_t copy_state_async(State* pinned, hipStream_t stream) const {
        if (!usable() || tiered_) return hipErrorInvalidValue;
        return hipMemcpyAsync(pinned, scratch_.get(), sizeof(State), hipMemcpyDeviceToHost, stream);
    }

    [[nodiscard]] unsigned plane_bits() const noexcept { return plane_ ? plane_->view.bits : 0U; }

private:
    static std::shared_ptr<const ScreenedPlaneBuffers> upload_plane(const screened_head_plan::ResidentPlan& plan,
                                                                    unsigned rows, unsigned width) {
        const auto& plane = plan.plane;
        auto buffers = std::make_shared<ScreenedPlaneBuffers>();
        buffers->data = upload(plane.data.data(), plane.data.size());
        buffers->residual = upload(plane.residual.data(), plane.residual.size() * sizeof(float));
        buffers->amplitude = upload(plane.amplitude.data(), plane.amplitude.size() * sizeof(float));
        buffers->view = screened_head_plan::make_view(plan, buffers->data.get(), buffers->residual.get(),
                                                      buffers->amplitude.get(), rows, width, plane.layout.bits);
        buffers->bound = plan.bound;
        buffers->plane_bytes = plan.device_bytes() - plan.layout.bytes;
        return buffers;
    }

    void bind_plane(std::shared_ptr<const ScreenedPlaneBuffers> plane, HeadSpec head, unsigned max_lanes, int device) {
        if (!plane) return;
        const std::size_t scratch_bytes =
            max_lanes == 1U ? scratch_layout(head.rows, kCapacity).bytes
                            : screened_head_plan::lanes_layout(head.rows, kCapacity, max_lanes).bytes;
        scratch_ = allocate(scratch_bytes);
        plane_ = std::move(plane);
        scratch_bytes_ = scratch_bytes;
        max_lanes_ = max_lanes;
        shared_limit_ = hip_screened_head::shared_limit(device);
        head_ = head;
    }

    void build(const std::uint16_t* device_weights, unsigned rows, unsigned width, float softcap, hipStream_t stream,
               unsigned bits, unsigned max_lanes) {
        if (max_lanes == 0U || max_lanes > screened_head_plan::kMaxLanes) return;
        int device = 0;
        check(hipGetDevice(&device));
        const std::size_t count = std::size_t{rows} * width;
        if (const auto opt = tiered_head::resolve(); opt.enabled && !unimodal_) {
            const auto* direct = static_cast<const std::uint16_t*>(direct_host_view_if_uma(device_weights, device));
            std::vector<std::uint16_t> host;
            if (direct) {
                check(hipStreamSynchronize(stream));
            } else {
                host.resize(count);
                check(hipMemcpyAsync(host.data(), device_weights, count * sizeof(std::uint16_t),
                                     hipMemcpyDeviceToHost, stream));
                check(hipStreamSynchronize(stream));
            }
            const auto* bytes_ptr = reinterpret_cast<const std::uint8_t*>(direct ? direct : host.data());
            tiered_ = tiered_head::Resident::build(
                {rows, width, tiered_head::Format::bf16, 2U * width, tiered_head::bf16_order, softcap},
                device_weights, {bytes_ptr, count * sizeof(std::uint16_t)},
                max_lanes, stream, opt);
            if (tiered_) max_lanes_ = max_lanes;
            return;
        }
        const HeadSpec head{device_weights, rows, width, softcap};
        const ScreenedPlaneKey key{device, reinterpret_cast<std::uintptr_t>(device_weights), 0U,
                                   std::size_t{width} * sizeof(std::uint16_t), rows, width, bits,
                                   ScreenedPlaneDtype::bf16};
        if (auto cached = screened_plane_cache().lookup(key)) {
            bind_plane(std::move(cached), head, max_lanes, device);
            return;
        }
        const auto* direct = static_cast<const std::uint16_t*>(direct_host_view_if_uma(device_weights, device));
        std::vector<std::uint16_t> host;
        if (direct) {
            check(hipStreamSynchronize(stream));
        } else {
            host.resize(count);
            check(hipMemcpyAsync(host.data(), device_weights, count * sizeof(std::uint16_t),
                                 hipMemcpyDeviceToHost, stream));
            check(hipStreamSynchronize(stream));
        }
        const auto plan = screened_head_plan::plan_resident(
            std::span<const std::uint16_t>{direct ? direct : host.data(), count}, rows, width, bits);
        host = {};
        if (!plan.usable) return;
        auto buffers = screened_plane_cache().insert_or_get(key, upload_plane(plan, rows, width));
        bind_plane(std::move(buffers), head, max_lanes, device);
    }

public:

    // x: FP32 [width] on the device; device_reply: device-visible reply (mapped pinned). Same token and status as the
    // full head + enqueue_hip_greedy_rows over the same rows.
    hipError_t enqueue(const float* x, HipGreedyRowsReply* device_reply, hipStream_t stream) const {
        if (!usable()) return hipErrorNotReady;
        if (tiered_) return enqueue_lanes(x, 1U, tiered_->image().shape.width, device_reply, stream);
        return enqueue_screened_greedy(plane_->view, plane_->bound, head_, x,
                                       static_cast<std::uint8_t*>(scratch_.get()), kCapacity,
                                       device_reply, stream, Grids{}, unimodal_ ? &*unimodal_ : nullptr);
    }

    [[nodiscard]] unsigned max_lanes() const noexcept { return max_lanes_; }

    // Load-time sizing for a cohort. Scratch can grow independently of the resident plane.
    bool reserve_lanes(unsigned lanes) {
        if (!usable() || lanes == 0U || lanes > screened_head_plan::kMaxLanes) return false;
        if (lanes <= max_lanes_) return true;
        if (tiered_) {
            if (!tiered_->reserve(lanes)) return false;
            max_lanes_ = lanes;
            return true;
        }
        const auto bytes = screened_head_plan::lanes_layout(head_.rows, kCapacity, lanes).bytes;
        void* data = nullptr;
        const auto status = hipMalloc(&data, bytes);
        if (status == hipErrorOutOfMemory) {
            static_cast<void>(hipGetLastError());
            return false;
        }
        check(status);
        scratch_.reset(data);
        scratch_bytes_ = bytes;
        max_lanes_ = lanes;
        return true;
    }

    // lanes rows x + l * x_stride (FP32, x_stride a multiple of 4 floats >= width), device_replies[lanes]: lane l gets
    // the token and status enqueue() gives on that row alone. One lane is enqueue().
    hipError_t enqueue_lanes(const float* x, unsigned lanes, unsigned x_stride, HipGreedyRowsReply* device_replies,
                             hipStream_t stream, bool batched = false) const {
        if (!usable()) return hipErrorNotReady;
        if (lanes == 0U || lanes > max_lanes_) return hipErrorInvalidValue;
        if (tiered_) {
            if (!device_replies) return hipErrorInvalidValue;
            return tiered_->greedy(x, lanes, x_stride, TieredReply{device_replies}, stream);
        }
        const unsigned per = screened_head_plan::pass1_lanes(head_.width, lanes, shared_limit_);
        const screened_head_plan::Launch launch{plane_->view, plane_->bound, head_, x,
                                                static_cast<std::uint8_t*>(scratch_.get()),
                                                kCapacity, lanes, x_stride, Grids{}, per == 0U ? 1U : per};
        return enqueue_screened_greedy_lanes(launch, device_replies, stream, unimodal_ ? &*unimodal_ : nullptr, batched);
    }

private:
    struct TieredReply {
        HipGreedyRowsReply* replies;
        __device__ void operator()(unsigned lane, head_argmax::Pick pick) const {
            const bool valid = pick.index != head_argmax::kNone;
            const argmax::Partial best{pick.value, valid ? pick.index : 0U, pick.nonfinite ? 1U : 0U,
                                       valid ? 1U : 0U};
            replies[lane] = {best.token, argmax::status(best)};
        }
    };
    std::unique_ptr<tiered_head::Resident> tiered_;
    using Device = resident_memory::Device;
    static void check(hipError_t status) { resident_memory::check(status); }
    static Device allocate(std::size_t bytes) { return resident_memory::allocate(bytes); }
    static Device upload(const void* host, std::size_t bytes) { return resident_memory::upload(host, bytes); }

    std::shared_ptr<const ScreenedPlaneBuffers> plane_;
    Device scratch_;
    HeadSpec head_{};
    std::size_t scratch_bytes_ = 0;
    std::size_t shared_limit_ = 0;
    unsigned max_lanes_ = 0;
    std::optional<UnimodalHinges> unimodal_;
};

// The rescore trait (enqueue_rescore_rows) bound to one resident BF16 softcap head: the scratch of max_lanes lanes,
// allocated once (rescore_layout: ~0.8 MB per lane at a 200k-row head). For a low-bit image of the same rows that
// writes post-transform scores: each lane's top-k scores (plus the k-th key-prefix ties) take the bits of the incumbent
// BF16 row body and post-transform, in place. Engine-neutral; FAST (the approximate order chooses the rows).
// usable() false (the caller keeps the approximate scores) for an unsupported shape or lane count.
class ResidentRescore {
public:
    ResidentRescore(const std::uint16_t* device_weights, unsigned rows, unsigned width, float softcap,
                    unsigned max_lanes, unsigned k = screened_head_plan::kRescoreResidentK,
                    unsigned capacity = screened_head_plan::kRescoreResidentCapacity) {
        // The launch contract's shape part (rescore_launch_valid checks the rest on every enqueue).
        if (max_lanes == 0U || max_lanes > screened_head_plan::kMaxRescoreLanes || device_weights == nullptr || k == 0U ||
            k > screened_head_plan::kRescoreMaxK || capacity < k || capacity > screened_head_plan::kCapacity ||
            rows == 0U || width == 0U || width > screened_head_plan::kMaxWidth || width % 16U != 0U ||
            !(softcap > 0.0F) || !std::isfinite(softcap))
            return;
        const auto layout = screened_head_plan::rescore_layout(rows, capacity, max_lanes);
        if (layout.bytes == 0U) return;
        head_ = {device_weights, rows, width, softcap};
        k_ = k;
        capacity_ = capacity;
        scratch_bytes_ = layout.bytes;
        scratch_ = resident_memory::allocate(scratch_bytes_);
        max_lanes_ = max_lanes;
    }

    [[nodiscard]] bool usable() const noexcept { return scratch_ != nullptr; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return scratch_bytes_; }
    [[nodiscard]] unsigned max_lanes() const noexcept { return max_lanes_; }

    // lanes rows of activations x + l * x_stride (FP32, 16-byte aligned) whose approximate post-transform scores are
    // at scores + l * pitch (pitch >= rows). More lanes than max_lanes run as consecutive enqueues of <= max_lanes.
    hipError_t enqueue(const float* x, unsigned lanes, unsigned x_stride, float* scores, unsigned pitch,
                       hipStream_t stream) const {
        if (!usable()) return hipErrorNotReady;
        for (unsigned first = 0U; first < lanes; first += max_lanes_) {
            const unsigned n = std::min(max_lanes_, lanes - first);
            const screened_head_plan::RescoreLaunch launch{
                head_, x + std::size_t{first} * x_stride, scores + std::size_t{first} * pitch,
                static_cast<std::uint8_t*>(scratch_.get()), n, x_stride, pitch, k_, capacity_,
                1024U, scratch_bytes_};
            if (const auto e = enqueue_rescore_rows(launch, stream); e != hipSuccess) return e;
        }
        return hipSuccess;
    }

private:
    resident_memory::Device scratch_;
    HeadSpec head_{};
    std::size_t scratch_bytes_ = 0;
    unsigned k_ = 0, capacity_ = 0, max_lanes_ = 0;
};

}  // namespace strix::core::hip_screened_head
#endif
