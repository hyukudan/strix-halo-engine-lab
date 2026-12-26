#pragma once
// EXACT screened greedy LM head, CUDA bodies. Engine-neutral: rows / width / softcap / plane are arguments. The plan
// (State, PlaneView, HeadSpec, Grids, Launch, scratch layouts, launch contract, plane build) is core/screened_head_plan.hpp,
// the bound math and the invariant core/screened_head.hpp; the same plan drives the HIP bodies (core/hip_screened_head.hpp).
// Five fixed launches, no host read between them (graph-capture safe), each a separate stage function so a step program
// can bind them as five one-launch leaves:
//   1 prep     one block per lane: nx = inflated ||x||_2, the FALLBACK flag (non-finite x or overflow guard), state reset
//   2 pass1    warp per row tile (plan::pass1_tile_rows rows), up to kMaxPass1Lanes lanes per block (the plane row is
//              read once for all of them; lane groups folded into the block index, one wave of resident blocks):
//              y_hat, e, U (stored per lane), Lstar = max L (ordered-key atomic max per lane)
//   3 compact  per lane: candidates i with G(U_i) >= G(Lstar) -> ids (warp-aggregated atomic); FALLBACK or too many -> ALL
//   4 pass2    the incumbent R=1 FP32 head row body (dense_bf16_fp32_r1_mapped, the mapped trait of
//              dense_bf16_fp32_r1_store) on each lane's candidate rows, storing G(y) = softcap(bf16(y)) like the incumbent
//   5 pick     one block per lane: the shared head pick (strix::head_argmax rule) over the candidates, ids as indices,
//              handed to Emit as row = lane
// The token and the status are the incumbent's by construction: candidate logits are computed by the incumbent body, the
// pick is the incumbent rule (a total order, so any visiting order gives the same Pick), and every row that could be
// the argmax or tie it is a candidate (monotone G, rigorous bound). Fallback (non-finite x, nx * max A >= 1e37, a
// non-finite bound, more than `capacity` candidates) runs pass 2 and the pick on ALL rows of that lane. With finite x
// and the guard met every incumbent logit is finite (|y| <= ||w|| ||x|| (1 + gamma) < 1e37), so the incumbent's
// non-finite count is 0 exactly when the screened one is.
// Lanes: lane l of a multi-row head is bitwise the R=1 head of its row; the incumbent multi-row FP32 rows kernel keeps the
// same per-(output, row) order (dense.cu dot_bf16), so lane l also equals row l of the multi-row head.
// Runner-up trait (Launch::runner_up): the threshold is the second-largest lower bound, so the candidates cover the
// first and the second row and launch_pick2 emits the shared top-2 (head_argmax::Pick2) of the full head.
#include <cuda_runtime.h>

#include <cmath>
#include <limits>
#include <type_traits>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.cuh"
#include "core/kernel_shared_memory_grants.hpp"
#include "core/row_transforms.hpp"
#include "core/screened_head.hpp"
#include "core/screened_head_plan.hpp"
#include "core/tiered_head_resident.hpp"
#include "core/streaming_weight_load.hpp"
#include "dense/rows_bf16_epilogue.cuh"
#include "head_argmax.cuh"
#include "head_screened_compact.cuh"
#include "resident_tail.cuh"
#include "strix/head_argmax.hpp"

namespace strix::cuda::core::head_screened {

namespace ha = ::strix::head_argmax;
namespace plan = ::strix::core::screened_head_plan;
namespace sh = ::strix::core::screened_head;
namespace tiered = ::strix::core::tiered_head;

using plan::Grids;
using plan::HeadSpec;
using plan::Launch;
using plan::PlaneView;
using plan::State;

// The incumbent post-transform: softcap(bf16(y)) when cap > 0, identity (raw FP32 logit) when cap == 0.
__device__ __forceinline__ float head_transform(float y, float cap) {
    return cap > 0.0F ? ::strix::core::row_transforms::bf16_softcap(y, cap) : y;
}

namespace detail {

inline constexpr unsigned pass1_tile_limit = 2U;

// The explicit graph executor owns its edge types. Only eager submission and
// stream capture can opt these stages into the runtime's programmatic edges.
inline bool stage_pdl_requested() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_SCREENED_HEAD_PDL", true, EnvFlagMatch::exact);
    return enabled && serve::resident_tail_overlap_enabled();
}

inline bool stage_pdl_enabled() {
    return stage_pdl_requested() && !cuda_core::explicit_graph_edges && cuda_core::pdl_enabled();
}

inline bool stage_stream_weights_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_SCREENED_HEAD_STREAM_WEIGHTS", true, EnvFlagMatch::exact);
    return enabled;
}

// Every dependent block waits before reading lane flags or touching scratch.
template <bool Pdl>
__device__ __forceinline__ void enter_stage() {
    if constexpr (Pdl) (void)cuda_core::resident_tail::enter();
}

template <class Kernel, class... Args>
cudaError_t select_stage(Kernel ordered, Kernel dependent, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    if (stage_pdl_enabled()) return cuda_core::launch_pdl(dependent, grid, block, stream, args...);
    ordered<<<grid, block, 0, stream>>>(args...);
    return cudaGetLastError();
}

// Lane strides of the scratch parts (elements), carried by value into every kernel.
struct Strides {
    unsigned x, ids, upper, y;
};

// Kernels are templates (one implicit instantiation per program, as in head_argmax.cuh) so several TUs may include this.
template <bool Pdl>
__global__ void __launch_bounds__(256) prep_kernel(const float* x, unsigned x_stride, unsigned width, sh::Bound bound,
                                                   float max_amplitude, State* state, unsigned* key2) {
    enter_stage<Pdl>();
    __shared__ float partial[8];
    x += std::size_t{blockIdx.x} * x_stride;
    float s = 0.0F;
    for (unsigned k = threadIdx.x; k < width; k += 256U) s = __fmaf_rn(x[k], x[k], s);
    s = ::strix::cuda_core::warp_sum_xor(s);
    if ((threadIdx.x & 31U) == 0U) partial[threadIdx.x / 32U] = s;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float t = 0.0F;
        for (unsigned w = 0; w < 8U; ++w) t = __fadd_rn(t, partial[w]);
        const float nx = __fsqrt_rn(__fmul_rn(__fadd_rn(t, bound.sum_abs), bound.sum_inflate));
        State& st = state[blockIdx.x];
        st.nx = nx;
        st.flag = __fmul_rn(nx, max_amplitude) < sh::kOverflowGuard ? 0U : 1U;  // NaN / inf -> 1
        st.count = 0U;
        st.lkey = 0U;
        key2[blockIdx.x] = 0U;
    }
}

// Lane group g = block % groups serves lanes [g * Lanes, min(lanes, (g + 1) * Lanes)); xs holds their activations
// ([Lanes][width]). Each warp carries TileRows consecutive plane rows (plan::pass1_tile_rows): the activations it reads
// from shared memory for one unit serve all of them. Per (row, lane) the arithmetic is the one-row form's (thread t folds
// units t, t + 32, ... in order, then the warp sum), so every bound is bitwise independent of the schedule.
// Top2 (runner-up trait) also tracks the second-largest lower bound per lane in key2: each warp folds its own top two,
// then max(key1) and max(min(previous key1, own first), own second) give the global second-largest of the multiset.
template <unsigned Bits, unsigned Lanes, bool Top2, bool Pdl, bool StreamWeights>
// Two blocks per SM. At eight lanes the four-row tile spills the per-lane
// maxima across the K loop. Limit the live tile to 16 accumulators and 16
// decoded weights. Each row still visits the same units in the same order.
__global__ void __launch_bounds__(plan::kPass1Waves * 32U, 2) pass1_kernel(PlaneView plane, const float* x, unsigned lanes,
                                                                        unsigned groups, Strides strides, sh::Bound bound,
                                                                        State* state, float* upper, unsigned* key2) {
    enter_stage<Pdl>();
    constexpr unsigned TileRows = plan::pass1_tile_rows(Lanes, pass1_tile_limit);
    extern __shared__ __align__(16) float xs[];
    __shared__ float nxs[Lanes];
    const auto map = plan::pass1_map(blockIdx.x, gridDim.x, groups);
    const unsigned first = map.group * Lanes;
    const unsigned live = lanes - first < Lanes ? lanes - first : Lanes;
    bool any = false;
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) {
        const bool on = l < live && state[first + l].flag == 0U;
        any = any || on;
        if (threadIdx.x == 0U) nxs[l] = on ? state[first + l].nx : 0.0F;
    }
    if (!any) return;  // uniform: every lane of this group runs the full head
    const unsigned warp = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned quads = plane.width / 4U;
    for (unsigned i = threadIdx.x; i < Lanes * quads; i += blockDim.x) {
        const unsigned l = i / quads, q = i % quads;
        reinterpret_cast<float4*>(xs)[i] = l < live ? reinterpret_cast<const float4*>(
                                                          x + std::size_t{first + l} * strides.x)[q]
                                                    : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
    __syncthreads();
    const unsigned units = plane.width / sh::kUnit;
    float lmax[Lanes], lmax2[Lanes];
    unsigned bad = 0U;  // bit l: lane l saw a non-finite bound
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) lmax[l] = lmax2[l] = __int_as_float(static_cast<int>(0xff800000U));  // -inf
    const unsigned tiles = (plane.rows + TileRows - 1U) / TileRows, step = plan::pass1_tile_step(map);
    for (unsigned tile = plan::pass1_first_tile(map, warp); tile < tiles; tile += step) {
        const unsigned row0 = tile * TileRows;
        const std::uint8_t* base[TileRows];
#pragma unroll
        for (unsigned r = 0; r < TileRows; ++r)  // a clipped tail row re-reads row0 (in bounds) and is never stored
            base[r] = plane.data + std::size_t{row0 + r < plane.rows ? row0 + r : row0} * plane.row_bytes;
        float acc[TileRows][Lanes];
#pragma unroll
        for (unsigned r = 0; r < TileRows; ++r)
#pragma unroll
            for (unsigned l = 0; l < Lanes; ++l) acc[r][l] = 0.0F;
        for (unsigned u = lane; u < units; u += 32U) {
            float q[TileRows][8], s[TileRows];
#pragma unroll
            for (unsigned r = 0; r < TileRows; ++r) {
                if constexpr (Bits == 6U) {
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        q[r][j] = static_cast<float>(sh::six_bit_code(base[r], 8U * u + j));
                } else if constexpr (Bits < 8U) {
                    using Word = std::conditional_t<Bits == 2U, std::uint16_t, unsigned>;
                    const unsigned word = ::strix::core::streaming_weight_load(
                        reinterpret_cast<const Word*>(base[r] + sizeof(Word) * u), StreamWeights);
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        q[r][j] = static_cast<float>(sh::offset_binary_code(word, Bits, j));
                } else {
                    const uint2 word = ::strix::core::streaming_weight_load(
                        reinterpret_cast<const uint2*>(base[r] + 8U * u), StreamWeights);
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) {
                        const unsigned w32 = j < 4U ? word.x : word.y;
                        q[r][j] = static_cast<float>(
                            static_cast<int>(static_cast<std::int8_t>((w32 >> (8U * (j % 4U))) & 255U)));
                    }
                }
                const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(base[r] + plane.scales_offset);
                s[r] = __uint_as_float(static_cast<unsigned>(scales[u / 4U]) << 16U);
            }
#pragma unroll
            for (unsigned l = 0; l < Lanes; ++l) {
                const float4 x0 = *reinterpret_cast<const float4*>(xs + l * plane.width + 8U * u);
                const float4 x1 = *reinterpret_cast<const float4*>(xs + l * plane.width + 8U * u + 4U);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (unsigned r = 0; r < TileRows; ++r) {
                    float inner = 0.0F;
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) inner = __fmaf_rn(q[r][j], xv[j], inner);
                    acc[r][l] = __fmaf_rn(s[r], inner, acc[r][l]);
                }
            }
        }
#pragma unroll
        for (unsigned r = 0; r < TileRows; ++r) {
            const unsigned row = row0 + r;
            if (row >= plane.rows) break;  // warp-uniform
            const float slack = __fmul_rn(bound.gamma, plane.amplitude[row]);
            const float residual = plane.residual[row];
#pragma unroll
            for (unsigned l = 0; l < Lanes; ++l) {
                const float yhat = ::strix::cuda_core::warp_sum_xor(acc[r][l]);
                const float e = __fadd_rn(__fmul_rn(__fmul_rn(nxs[l], __fadd_rn(residual, slack)), bound.margin),
                                          bound.abs_slack);
                // Outward-rounded interval: L <= yhat - e (round down), U >= yhat + e (round up), both as real numbers.
                const float hi = __fadd_ru(yhat, e), lo = __fadd_rd(yhat, -e);
                if (l < live) {
                    if (lane == 0U) upper[std::size_t{first + l} * strides.upper + row] = hi;
                    if (!(isfinite(hi) && isfinite(lo))) {
                        bad |= 1U << l;
                    } else if constexpr (Top2) {
                        if (lo > lmax[l]) {
                            lmax2[l] = lmax[l];
                            lmax[l] = lo;
                        } else if (lo > lmax2[l]) {
                            lmax2[l] = lo;
                        }
                    } else {
                        lmax[l] = fmaxf(lmax[l], lo);
                    }
                }
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) {
            if (l >= live) continue;
            if ((bad >> l) & 1U) atomicOr(&state[first + l].flag, 1U);
            const float none = __int_as_float(static_cast<int>(0xff800000U));
            if (lmax[l] > none) {
                const unsigned k1 = order_key(lmax[l]);
                const unsigned previous = atomicMax(&state[first + l].lkey, k1);
                if constexpr (Top2) {
                    atomicMax(&key2[first + l], previous < k1 ? previous : k1);
                    if (lmax2[l] > none) atomicMax(&key2[first + l], order_key(lmax2[l]));
                }
            }
        }
    }
}

// blockIdx.y = lane. Top2: the threshold is the second-largest lower bound; none (fewer than two finite bounds) runs
// every row.
template <bool Top2, bool Pdl>
__global__ void __launch_bounds__(plan::kCompactThreads) compact_kernel(const float* upper, unsigned rows, float cap,
                                                                        unsigned capacity, Strides strides, State* state,
                                                                        std::uint32_t* ids, const unsigned* key2) {
    enter_stage<Pdl>();
    State& st = state[blockIdx.y];
    const unsigned key = Top2 ? key2[blockIdx.y] : st.lkey;
    if (st.flag != 0U || (Top2 && key == 0U)) {
        if (blockIdx.x == 0U && threadIdx.x == 0U) st.count = plan::kAllRows;
        return;
    }
    upper += std::size_t{blockIdx.y} * strides.upper;
    ids += std::size_t{blockIdx.y} * strides.ids;
    const float threshold = head_transform(key_value(key), cap);
    for (unsigned base = blockIdx.x * plan::kCompactThreads; base < rows; base += gridDim.x * plan::kCompactThreads) {
        const unsigned i = base + threadIdx.x;
        const bool hit = i < rows && head_transform(upper[i], cap) >= threshold;
        append_candidate(hit, i, capacity, ids, &st.count);
    }
}

namespace candidates = ::strix::core::screened_head_candidates;

struct PackedWarpSum {
    __device__ float operator()(float value) const { return ::strix::cuda_core::warp_sum_xor(value); }
};

struct PackedSoftcap {
    float cap;
    __device__ float operator()(float value) const { return head_transform(value, cap); }
};

template <candidates::Format Format, bool Pdl>
__global__ void __launch_bounds__(plan::kPackedPass2Threads) packed_pass2_kernel(HeadSpec head, const float* x, float* y,
    const std::uint32_t* ids, const State* state, unsigned capacity, Strides strides) {
    enter_stage<Pdl>();
    const std::size_t row = blockIdx.y;
    candidates::rescore<Format>(head.candidates, head.width, head.rows, capacity, x + row * strides.x,
        y + row * strides.y, ids + row * strides.ids, state[row].count,
        PackedWarpSum{}, PackedSoftcap{head.softcap});
}

// BF16 -> FP32 activation row widener (template so several TUs may include this header without duplicate symbols).
template <class Src = std::uint16_t>
__global__ void __launch_bounds__(256) widen_bf16_rows_kernel(const Src* src, unsigned rows,
                                                              unsigned width, unsigned src_stride,
                                                              float* dst, unsigned dst_stride) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t{rows} * width;
    if (idx >= total) return;
    const std::size_t r = idx / width;
    const std::size_t c = idx % width;
    dst[r * dst_stride + c] = __uint_as_float(static_cast<unsigned>(src[r * src_stride + c]) << 16U);
}

// Q8_0 pass-2 kernel (mapped candidate rows, or all rows when count > capacity).
// When width is a multiple of 256, uses the exact prefetch8 Q8_0 FMA order (lm_head_q8_fma_body.inc) so candidate
// logits and greedy picks are bit-identical to the incumbent Q8_0 LM head. Otherwise uses block-ordered Q8_0 FMA.
template <bool Pdl>
__global__ void __launch_bounds__(256) q8_pass2_kernel(HeadSpec head, const float* x, float* y,
                                                       const std::uint32_t* ids, const State* state,
                                                       unsigned capacity, Strides strides) {
    enter_stage<Pdl>();
    const std::size_t lane_row = blockIdx.y;
    const unsigned count = state[lane_row].count;
    const bool all = count > capacity;
    const unsigned n = all ? head.rows : count;
    if (blockIdx.x * 8U >= n) return;
    const unsigned warp = threadIdx.x / 32U;
    const unsigned lane = threadIdx.x & 31U;
    const float* xrow = x + lane_row * strides.x;
    float* yrow = y + lane_row * strides.y;
    const std::uint32_t* idrow = ids + lane_row * strides.ids;
    const unsigned width = head.width;
    const std::size_t row_bytes = head.q8_row_bytes;
    const std::uint8_t* wbase = head.q8_data;
    const bool prefetch8 = (width % 256U) == 0U;
    for (unsigned idx = blockIdx.x * 8U + warp; idx < n; idx += gridDim.x * 8U) {
        const unsigned row = all ? idx : idrow[idx];
        const std::uint8_t* blocks = wbase + std::size_t{row} * row_bytes;
        float dot = 0.0F;
        if (prefetch8) {
            float partial[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            for (unsigned chunk = 0U; chunk < width; chunk += 256U) {
                const unsigned feature = chunk + 8U * lane;
                const std::uint8_t* blk = blocks + std::size_t{feature / 32U} * 34U;
                const auto* h = reinterpret_cast<const std::uint16_t*>(blk);
                const float scale = __half2float(__ushort_as_half(h[0]));
                const unsigned o = 1U + (feature % 32U) / 2U;
                const std::uint16_t pairs[4] = {h[o], h[o + 1U], h[o + 2U], h[o + 3U]};
                const float4 x0 = *reinterpret_cast<const float4*>(xrow + feature);
                const float4 x1 = *reinterpret_cast<const float4*>(xrow + feature + 4U);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (unsigned l = 0U; l < 8U; ++l) {
                    const signed char code = static_cast<signed char>((pairs[l / 2U] >> (8U * (l % 2U))) & 255U);
                    partial[l] = __fmaf_rn(xv[l], __fmul_rn(scale, static_cast<float>(code)), partial[l]);
                }
            }
#pragma unroll
            for (unsigned d = 16U; d > 0U; d /= 2U)
#pragma unroll
                for (unsigned l = 0U; l < 8U; ++l) {
                    const float partner = __shfl_down_sync(0xffffffffU, partial[l], d);
                    if (lane < d) partial[l] = __fadd_rn(partial[l], partner);
                }
            if (lane == 0U) {
                partial[0] = __fadd_rn(partial[0], partial[4]);
                partial[1] = __fadd_rn(partial[1], partial[5]);
                partial[2] = __fadd_rn(partial[2], partial[6]);
                partial[3] = __fadd_rn(partial[3], partial[7]);
                partial[0] = __fadd_rn(partial[0], partial[2]);
                partial[1] = __fadd_rn(partial[1], partial[3]);
                dot = __fadd_rn(partial[0], partial[1]);
            }
        } else {
            const unsigned nblocks = width / 32U;
            float acc = 0.0F;
            for (unsigned b = lane; b < nblocks; b += 32U) {
                const std::uint8_t* blk = blocks + std::size_t{b} * 34U;
                const auto* h = reinterpret_cast<const std::uint16_t*>(blk);
                const float scale = __half2float(__ushort_as_half(h[0]));
                for (unsigned j = 0U; j < 16U; ++j) {
                    const std::uint16_t pair = h[1U + j];
                    const signed char c0 = static_cast<signed char>(pair & 255U);
                    const signed char c1 = static_cast<signed char>(pair >> 8U);
                    acc = __fmaf_rn(xrow[b * 32U + 2U * j], __fmul_rn(scale, static_cast<float>(c0)), acc);
                    acc = __fmaf_rn(xrow[b * 32U + 2U * j + 1U], __fmul_rn(scale, static_cast<float>(c1)), acc);
                }
            }
            dot = ::strix::cuda_core::warp_sum_xor(acc);
        }
        if (lane == 0U) yrow[idx] = head_transform(dot, head.softcap);
    }
}

// Draft pick over rescored candidates: emits (token, softmax_prob_over_candidates) to out[lane * out_stride + {0,1}]
// and token to next_token[lane]. When launched with runner_up = true, both top-1 and top-2 (plus all rows with
// upper >= L_(2)) are guaranteed in the candidate set, so the argmax token is exact and the top-k softmax estimate
// reflects close competitors for min_probability early stopping.
template <bool Pdl>
__global__ void __launch_bounds__(256) pick_draft_kernel(const float* y, const std::uint32_t* ids,
                                                         const State* state, unsigned rows, unsigned capacity,
                                                         Strides strides, const std::uint32_t* token_ids,
                                                         std::uint32_t* out, unsigned out_stride,
                                                         std::uint32_t* next_token) {
    enter_stage<Pdl>();
    const unsigned lane_row = blockIdx.x;
    const unsigned count = state[lane_row].count;
    y += std::size_t{lane_row} * strides.y;
    ids += std::size_t{lane_row} * strides.ids;
    const bool all = count > capacity;
    const unsigned n = all ? rows : count;
    ha::Pick p;
    for (unsigned i = threadIdx.x; i < n; i += 256U) {
        const float v = y[i];
        const std::uint32_t id = all ? i : ids[i];
        if (!isfinite(v)) ++p.nonfinite;
        else if (ha::better(v, id, p.value, p.index)) { p.value = v; p.index = id; }
    }
    p = ::strix::cuda::core::head_argmax::detail::block_merge(p);
    __shared__ float best_val;
    __shared__ unsigned best_idx;
    __shared__ unsigned best_nf;
    __shared__ float partial[8];
    if (threadIdx.x == 0U) {
        best_val = p.value;
        best_idx = p.index;
        best_nf = p.nonfinite;
    }
    __syncthreads();
    const float m = best_val;
    const unsigned arg = best_idx;
    const unsigned nf = best_nf;
    float s = 0.0F;
    if (arg < rows && nf == 0U) {
        for (unsigned i = threadIdx.x; i < n; i += 256U) s = __fadd_rn(s, __expf(__fsub_rn(y[i], m)));
    }
    s = ::strix::cuda_core::warp_sum_xor(s);
    if ((threadIdx.x & 31U) == 0U) partial[threadIdx.x / 32U] = s;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float total = 0.0F;
        for (unsigned w = 0U; w < 8U; ++w) total = __fadd_rn(total, partial[w]);
        const unsigned token = arg < rows ? (token_ids ? token_ids[arg] : arg) : 0U;
        const float prob = (arg < rows && nf == 0U && total > 0.0F && isfinite(total)) ? __fdiv_rn(1.0F, total) : 0.0F;
        std::uint32_t* dst = out + std::size_t{lane_row} * out_stride;
        dst[0] = token;
        dst[1] = __float_as_uint(prob);
        if (next_token) next_token[lane_row] = token;
    }
}

// y already holds G(y) (stored by the mapped pass 2 like the incumbent's softcap store): fold with the shared rule
// (P = ha::Pick, or ha::Pick2 for the runner-up trait). blockIdx.x = lane; emit(lane, P).
template <class Emit, class P, bool Pdl>
__global__ void __launch_bounds__(256) pick_kernel(const float* y, const std::uint32_t* ids, const State* state,
                                                   unsigned rows, unsigned capacity, Strides strides, Emit emit) {
    enter_stage<Pdl>();
    const unsigned count = state[blockIdx.x].count;
    y += std::size_t{blockIdx.x} * strides.y;
    ids += std::size_t{blockIdx.x} * strides.ids;
    const bool all = count > capacity;
    const unsigned n = all ? rows : count;
    P p;
    for (unsigned i = threadIdx.x; i < n; i += 256U) {
        const float v = y[i];
        const std::uint32_t id = all ? i : ids[i];
        if constexpr (std::is_same_v<P, ha::Pick2>) {
            if (!isfinite(v)) ++p.first.nonfinite;
            else ha::push2(p, v, id);
        } else {
            if (!isfinite(v)) ++p.nonfinite;
            else if (ha::better(v, id, p.value, p.index)) { p.value = v; p.index = id; }
        }
    }
    p = ::strix::cuda::core::head_argmax::detail::block_merge(p);
    if (threadIdx.x == 0U) emit(blockIdx.x, p);
}

struct Parts {
    State* state;
    std::uint32_t* ids;
    float* upper;
    float* y;
    unsigned* key2;
    Strides strides;
};

inline Parts parts(const Launch& a) {
    const auto layout = plan::lanes_layout(a.head.rows, a.capacity, a.lanes);
    const auto narrow = [](std::size_t v) { return static_cast<unsigned>(v); };
    return {reinterpret_cast<State*>(a.scratch), reinterpret_cast<std::uint32_t*>(a.scratch + layout.ids),
            reinterpret_cast<float*>(a.scratch + layout.upper), reinterpret_cast<float*>(a.scratch + layout.y),
            reinterpret_cast<unsigned*>(a.scratch + layout.key2),
            {a.lanes > 1U ? a.x_stride : a.head.width, narrow(layout.ids_stride), narrow(layout.upper_stride),
             narrow(layout.y_stride)}};
}

// The block limit covers both dynamic xs and static nxs[Lanes]. Reserve
// the largest nxs when planning so smaller devices split into lane groups.
inline constexpr std::size_t pass1_static_bytes = plan::kMaxPass1Lanes * sizeof(float);
inline constexpr std::size_t default_dynamic_limit = 48U * 1024U - pass1_static_bytes;

inline std::size_t shared_limit(int device) {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess || optin <= 0)
        return default_dynamic_limit;
    const auto limit = static_cast<std::size_t>(optin);
    return limit > pass1_static_bytes ? limit - pass1_static_bytes : 0U;
}

template <unsigned Bits, unsigned Lanes, bool Top2, bool Pdl, bool StreamWeights>
cudaError_t ensure_pass1_shared(std::size_t bytes) {
    if (bytes <= default_dynamic_limit) return cudaSuccess;
    int device = 0;
    if (const auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
    static ::strix::core::KernelSharedMemoryGrants grants;
    return grants.ensure(device, bytes, [](std::size_t requested) {
        return cudaFuncSetAttribute(pass1_kernel<Bits, Lanes, Top2, Pdl, StreamWeights>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(requested));
    });
}

template <unsigned Bits, bool Top2>
cudaError_t pass1_form(const Launch& a, const Parts& p, cudaStream_t stream, bool launch, unsigned* resident = nullptr) {
    // The kernel form, the group count and the geometry all come from the launch (a.pass1_lanes), the bound one
    // (plan::pass1_grid): a caller cannot pass a lane count that disagrees with the grid.
    const unsigned per_group = a.pass1_lanes;
    const auto geometry = plan::pass1_grid(a);
    const std::size_t smem = geometry.shared_bytes;
    const unsigned groups = plan::pass1_groups(a.lanes, per_group);
    const dim3 grid(geometry.blocks), block(geometry.threads);
    const auto run = [&]<unsigned Lanes, bool Pdl, bool StreamWeights>() {
        const auto kernel = pass1_kernel<Bits, Lanes, Top2, Pdl, StreamWeights>;
        if (const auto e = ensure_pass1_shared<Bits, Lanes, Top2, Pdl, StreamWeights>(smem); e != cudaSuccess)
            return e;
        if (resident) {  // host query at load: SMs x blocks per SM of this instantiation at this shared size
            int device = 0, sms = 0, per_sm = 0;
            if (const auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
            if (const auto e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device); e != cudaSuccess)
                return e;
            if (const auto e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel,
                                                                             static_cast<int>(block.x), smem);
                e != cudaSuccess)
                return e;
            *resident = static_cast<unsigned>(sms > 0 ? sms : 0) * static_cast<unsigned>(per_sm > 0 ? per_sm : 0);
        }
        if (!launch) return cudaSuccess;
        if constexpr (Pdl) {
            return cuda_core::launch_pdl_smem(kernel, grid, block, smem, stream, a.plane, a.x, a.lanes, groups,
                                              p.strides, a.bound, p.state, p.upper, p.key2);
        } else {
            kernel<<<grid, block, smem, stream>>>(a.plane, a.x, a.lanes, groups, p.strides, a.bound, p.state,
                                                 p.upper, p.key2);
            return cudaGetLastError();
        }
    };
    // Multiple lane groups scan the same plane. Keep the incumbent cache policy
    // whenever the next group can reuse the code lines from this group.
    const bool stream_weights = stage_stream_weights_enabled() && groups == 1U;
    const bool pdl = stage_pdl_enabled();
    const auto bind = [&]<unsigned Lanes, bool StreamWeights>() {
        // Eager and explicit-edge execution can use the same ResidentScreen.
        // Set the other form's dynamic shared-memory limit at prepare too.
        if (!launch && stage_pdl_requested()) {
            const auto e = pdl ? ensure_pass1_shared<Bits, Lanes, Top2, false, StreamWeights>(smem)
                               : ensure_pass1_shared<Bits, Lanes, Top2, true, StreamWeights>(smem);
            if (e != cudaSuccess) return e;
        }
        return pdl ? run.template operator()<Lanes, true, StreamWeights>()
                   : run.template operator()<Lanes, false, StreamWeights>();
    };
    const auto select = [&]<unsigned Lanes>() {
        return stream_weights ? bind.template operator()<Lanes, true>()
                              : bind.template operator()<Lanes, false>();
    };
    switch (per_group) {
    case 1U: return select.template operator()<1U>();
    case 2U: return select.template operator()<2U>();
    case 4U: return select.template operator()<4U>();
    case 8U: return select.template operator()<8U>();
    default: return cudaErrorInvalidValue;
    }
}

template <unsigned Bits>
cudaError_t pass1_bits(const Launch& a, const Parts& p, cudaStream_t stream, bool launch,
                       unsigned* resident = nullptr) {
    return a.runner_up ? pass1_form<Bits, true>(a, p, stream, launch, resident)
                       : pass1_form<Bits, false>(a, p, stream, launch, resident);
}

}  // namespace detail

// Lanes per pass-1 block row on this device (0: the width does not fit; the caller keeps the full head).
inline unsigned pass1_lanes(unsigned width, unsigned lanes, int device = 0) {
    return plan::pass1_lanes(width, lanes, detail::shared_limit(device));
}

// ---- The five stages (one kernel launch each). `a` must satisfy plan::launch_valid; enqueue() checks it once. ----
inline cudaError_t launch_prep(const Launch& a, cudaStream_t stream) {
    const auto p = detail::parts(a);
    const auto geometry = plan::lane_grid(a);
    return detail::select_stage(detail::prep_kernel<false>, detail::prep_kernel<true>, geometry.grid<dim3>(),
        geometry.block<dim3>(), stream, a.x, p.strides.x, a.head.width, a.bound, a.plane.max_amplitude, p.state, p.key2);
}

// Raises the pass-1 shared-memory limit of the launch's instantiation (host only; the owner runs it once at load for
// every lane count it will launch, so no enqueue inside a capture has to).
inline cudaError_t prepare_pass1(const Launch& a) {
    const auto p = detail::parts(a);
    return sh::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
        return detail::pass1_bits<Bits>(a, p, nullptr, false);
    });
}

// prepare_pass1 plus the pass-1 blocks the device holds at once for the launch's instantiation (Launch::pass1_resident;
// host only, at load).
inline cudaError_t prepare_pass1(const Launch& a, unsigned& resident) {
    const auto p = detail::parts(a);
    resident = 0U;
    return sh::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
        return detail::pass1_bits<Bits>(a, p, nullptr, false, &resident);
    });
}

inline cudaError_t launch_pass1(const Launch& a, cudaStream_t stream) {
    const auto p = detail::parts(a);
    return sh::dispatch_plane_bits(a.plane.bits, [&]<unsigned Bits> {
        return detail::pass1_bits<Bits>(a, p, stream, true);
    });
}

inline cudaError_t launch_compact(const Launch& a, cudaStream_t stream) {
    const auto p = detail::parts(a);
    const auto geometry = plan::compact_grid(a);
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    const auto launch = [&]<bool Top2>() {
        return detail::select_stage(detail::compact_kernel<Top2, false>, detail::compact_kernel<Top2, true>,
            grid, block, stream, p.upper, a.head.rows, a.head.softcap, a.capacity, p.strides, p.state, p.ids, p.key2);
    };
    return a.runner_up ? launch.template operator()<true>() : launch.template operator()<false>();
}

// Header-only BF16 -> FP32 activation widener for callers feeding BF16 hidden rows into the screened head.
inline cudaError_t launch_widen_bf16_rows(const std::uint16_t* src, unsigned rows, unsigned width, unsigned src_stride,
                                          float* dst, unsigned dst_stride, cudaStream_t stream) {
    if (rows == 0U || width == 0U) return cudaSuccess;
    if (!src || !dst || src_stride < width || dst_stride < width) return cudaErrorInvalidValue;
    const std::size_t total = std::size_t{rows} * width;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    detail::widen_bf16_rows_kernel<std::uint16_t><<<blocks, 256U, 0, stream>>>(
        src, rows, width, src_stride, dst, dst_stride);
    return cudaGetLastError();
}

// Header-only Q8_0 pass-2 launcher (zero link dependency on dense.cu).
inline cudaError_t launch_pass2_q8(const Launch& a, cudaStream_t stream) {
    if (!a.head.q8_data || a.head.width % 32U != 0U || a.head.q8_row_bytes < std::size_t{a.head.width / 32U} * 34U ||
        a.head.q8_row_bytes % 2U != 0U)
        return cudaErrorInvalidValue;
    const auto p = detail::parts(a);
    const auto geometry = plan::pass2_grid(a);
    return detail::select_stage(detail::q8_pass2_kernel<false>, detail::q8_pass2_kernel<true>,
        geometry.grid<dim3>(), geometry.block<dim3>(), stream, a.head, a.x, p.y, p.ids, p.state, a.capacity, p.strides);
}

inline cudaError_t launch_pass2(const Launch& a, cudaStream_t stream) {
    const auto p = detail::parts(a);
    const auto geometry = plan::pass2_grid(a);
    using enum detail::candidates::Format;
    if (a.head.candidates.format != none) {
        const auto launch = [&]<detail::candidates::Format Format>() {
            return detail::select_stage(detail::packed_pass2_kernel<Format, false>,
                detail::packed_pass2_kernel<Format, true>, geometry.grid<dim3>(), geometry.block<dim3>(), stream,
                a.head, a.x, p.y, p.ids, p.state, a.capacity, p.strides);
        };
        return a.head.candidates.format == int8_row ? launch.template operator()<int8_row>()
                                                    : launch.template operator()<q6p32>();
    }
    if (a.head.q8_data != nullptr) return launch_pass2_q8(a, stream);
    const ::strix::cuda_core::MappedLaneStrides lanes{p.strides.x, p.strides.y, p.strides.ids,
                                                      sizeof(State) / sizeof(std::uint32_t)};
    const auto store = a.head.softcap > 0.0F ? ::strix::cuda_core::Bf16Fp32Store::softcap
                                             : ::strix::cuda_core::Bf16Fp32Store::identity;
    return ::strix::cuda_core::dense_bf16_fp32_r1_mapped_epilogue(
        a.head.weights, a.x, p.y, p.ids, &p.state->count, a.capacity, a.head.rows, a.head.width,
        store, a.head.softcap, geometry.blocks[0], stream, geometry.blocks[1], lanes);
}

inline cudaError_t launch_pick_draft(const Launch& a, const std::uint32_t* token_ids, std::uint32_t* out,
                                     unsigned out_stride, std::uint32_t* next_token, cudaStream_t stream) {
    if (!out || out_stride < 2U) return cudaErrorInvalidValue;
    const auto p = detail::parts(a);
    const auto geometry = plan::lane_grid(a);
    return detail::select_stage(detail::pick_draft_kernel<false>, detail::pick_draft_kernel<true>,
        geometry.grid<dim3>(), geometry.block<dim3>(), stream, p.y, p.ids, p.state, a.head.rows, a.capacity, p.strides,
        token_ids, out, out_stride, next_token);
}

// emit(lane, ha::Pick) runs on the device once per lane (head_argmax Emit contract, the engine's adapter); the Pick's
// value is G(y) of the winner.
template <class Emit>
cudaError_t launch_pick(const Launch& a, Emit emit, cudaStream_t stream) {
    const auto p = detail::parts(a);
    const auto geometry = plan::lane_grid(a);
    return detail::select_stage(detail::pick_kernel<Emit, ha::Pick, false>, detail::pick_kernel<Emit, ha::Pick, true>,
        geometry.grid<dim3>(), geometry.block<dim3>(), stream, p.y, p.ids, p.state, a.head.rows, a.capacity, p.strides, emit);
}

// Runner-up trait of the pick: emit(lane, ha::Pick2), the shared top-2 (first == launch_pick's Pick bit for bit, second
// == the incumbent runner-up). Requires a runner_up launch (its candidates cover the second row).
template <class Emit>
cudaError_t launch_pick2(const Launch& a, Emit emit, cudaStream_t stream) {
    if (!a.runner_up) return cudaErrorInvalidValue;
    const auto p = detail::parts(a);
    const auto geometry = plan::lane_grid(a);
    return detail::select_stage(detail::pick_kernel<Emit, ha::Pick2, false>, detail::pick_kernel<Emit, ha::Pick2, true>,
        geometry.grid<dim3>(), geometry.block<dim3>(), stream, p.y, p.ids, p.state, a.head.rows, a.capacity, p.strides, emit);
}

// The device State of lane `lane` (diagnostics: copy it after the pick to read the candidate count / fallback).
inline const State* lane_state(const Launch& a, unsigned lane = 0U) {
    return reinterpret_cast<const State*>(a.scratch) + lane;
}

// Where an enqueue stopped (diagnostics; the status is unchanged). plan: the host launch contract rejected the record
// (plan_fault names the condition, no device call ran). Otherwise device is the stage's launch status; pending is the
// runtime error already recorded on this thread before prep (a launch status read with cudaGetLastError reports it too,
// so a stage named with pending != cudaSuccess may not be the first failure).
enum class Stage : std::uint8_t { none, plan, prep, pass1, compact, pass2, pick, tiered_head };
struct EnqueueFault {
    Stage stage = Stage::none;
    plan::LaunchFault plan_fault = plan::LaunchFault::none;
    cudaError_t device = cudaSuccess;
    cudaError_t pending = cudaSuccess;
};
inline const char* stage_name(Stage stage) noexcept {
    constexpr const char* names[] = {"none", "plan", "prep", "pass1", "compact", "pass2", "pick", "tiered head"};
    return names[static_cast<unsigned>(stage)];
}
// "plan (host): <condition>" or "device stage <name>: <error> (pending before enqueue: <error>)".
inline std::string describe(const EnqueueFault& f) {
    if (f.stage == Stage::none) return "no fault";
    if (f.stage == Stage::plan) {
        if (f.plan_fault == plan::LaunchFault::none) return "plan (host): runner-up pick without a runner-up launch";
        return "plan (host): " + std::string(plan::launch_fault_name(f.plan_fault));
    }
    return std::string("device stage ") + stage_name(f.stage) + ": " + cudaGetErrorString(f.device) +
           " (pending before enqueue: " + cudaGetErrorString(f.pending) + ")";
}

// The five launches in order (TopTwo: the runner-up pick, which needs a.runner_up). fault (optional, diagnostics): the
// stage that returned the status; with fault == nullptr no extra runtime call runs.
template <bool TopTwo = false, class Emit>
cudaError_t enqueue(const Launch& a, Emit emit, cudaStream_t stream, EnqueueFault* fault = nullptr) {
    if (const auto rejected = plan::launch_fault(a); rejected != plan::LaunchFault::none || (TopTwo && !a.runner_up)) {
        if (fault) *fault = {Stage::plan, rejected, cudaErrorInvalidValue, cudaSuccess};
        return cudaErrorInvalidValue;
    }
    const cudaError_t pending = fault ? cudaPeekAtLastError() : cudaSuccess;
    const auto stage = [&](Stage s, cudaError_t e) {
        if (fault && e != cudaSuccess) *fault = {s, plan::LaunchFault::none, e, pending};
        return e;
    };
    if (const auto e = stage(Stage::prep, launch_prep(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass1, launch_pass1(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::compact, launch_compact(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass2, launch_pass2(a, stream)); e != cudaSuccess) return e;
    if constexpr (TopTwo) return stage(Stage::pick, launch_pick2(a, emit, stream));
    else return stage(Stage::pick, launch_pick(a, emit, stream));
}

// Header-only Q8_0 five-stage enqueue (avoids referencing BF16 dense.cu symbols in standalone Q8_0 model libraries).
template <bool TopTwo = false, class Emit>
cudaError_t enqueue_q8(const Launch& a, Emit emit, cudaStream_t stream, EnqueueFault* fault = nullptr) {
    if (const auto rejected = plan::launch_fault(a);
        rejected != plan::LaunchFault::none || !a.head.q8_data || (TopTwo && !a.runner_up)) {
        if (fault) *fault = {Stage::plan, rejected, cudaErrorInvalidValue, cudaSuccess};
        return cudaErrorInvalidValue;
    }
    const cudaError_t pending = fault ? cudaPeekAtLastError() : cudaSuccess;
    const auto stage = [&](Stage s, cudaError_t e) {
        if (fault && e != cudaSuccess) *fault = {s, plan::LaunchFault::none, e, pending};
        return e;
    };
    if (const auto e = stage(Stage::prep, launch_prep(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass1, launch_pass1(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::compact, launch_compact(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass2, launch_pass2_q8(a, stream)); e != cudaSuccess) return e;
    if constexpr (TopTwo) return stage(Stage::pick, launch_pick2(a, emit, stream));
    else return stage(Stage::pick, launch_pick(a, emit, stream));
}

inline cudaError_t enqueue_q8_draft(const Launch& a, const std::uint32_t* token_ids, std::uint32_t* out,
                                    unsigned out_stride, std::uint32_t* next_token, cudaStream_t stream,
                                    EnqueueFault* fault = nullptr) {
    if (const auto rejected = plan::launch_fault(a); rejected != plan::LaunchFault::none || !a.head.q8_data) {
        if (fault) *fault = {Stage::plan, rejected, cudaErrorInvalidValue, cudaSuccess};
        return cudaErrorInvalidValue;
    }
    const cudaError_t pending = fault ? cudaPeekAtLastError() : cudaSuccess;
    const auto stage = [&](Stage s, cudaError_t e) {
        if (fault && e != cudaSuccess) *fault = {s, plan::LaunchFault::none, e, pending};
        return e;
    };
    if (const auto e = stage(Stage::prep, launch_prep(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass1, launch_pass1(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::compact, launch_compact(a, stream)); e != cudaSuccess) return e;
    if (const auto e = stage(Stage::pass2, launch_pass2_q8(a, stream)); e != cudaSuccess) return e;
    return stage(Stage::pick, launch_pick_draft(a, token_ids, out, out_stride, next_token, stream));
}

// Grids from the device: pass 1 / compact / pass 2 blocks as multiples of the SM count (no laboratory value compiled in).
inline Grids default_grids(int device = 0) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) return Grids{};
    const auto n = static_cast<unsigned>(sms);
    Grids g;
    g.pass1 = n * 8U;
    g.compact = n * 2U;
    g.pass2 = n * 4U;
    return g;
}

// The R=1 form over explicit device buffers. x: FP32 [width], 16-byte aligned. scratch: scratch_layout bytes, device.
template <class Emit>
cudaError_t enqueue_screened_greedy_cuda(const PlaneView& view, const sh::Bound& bound, const HeadSpec& head,
                                         const float* x, std::uint8_t* scratch, unsigned capacity, Emit emit,
                                         cudaStream_t stream, const Grids& grids) {
    return enqueue(Launch{view, bound, head, x, scratch, capacity, 1U, head.width, grids, 1U}, emit, stream);
}

// The resident screen of one BF16 softcap head: device plane, per-row norms, scratch for up to `max_lanes` lanes. Built
// once at load from the resident weights (one device -> host copy of the live rows). Plan, bound and view come from
// core/screened_head_plan.hpp.
class ResidentScreen {
public:
    static constexpr unsigned kCapacity = plan::kCapacity;

    // Empty (usable() false) when the shape is unsupported, a weight is non-finite or pass 1 cannot stage one lane:
    // the caller keeps the full head. softcap == 0 selects identity (raw FP32 logits, no softcap).
    ResidentScreen(const std::uint16_t* device_weights, unsigned rows, unsigned width, float softcap,
                   cudaStream_t stream, unsigned bits = 8U, unsigned max_lanes = 1U) {
        if (!plan::head_shape_supported(device_weights, rows, width, bits) ||
            (softcap != 0.0F && !(softcap > 0.0F && std::isfinite(softcap))) ||
            max_lanes == 0U || max_lanes > plan::kMaxLanes)
            return;
        std::vector<std::uint16_t> host(std::size_t{rows} * width);
        check(cudaMemcpyAsync(host.data(), device_weights, host.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                              stream));
        check(cudaStreamSynchronize(stream));
        const auto built = plan::plan_resident(host, rows, width, bits);
        build(built, {device_weights, rows, width, softcap}, max_lanes);
        // Explicit five-leaf programs and runner-up requests still use
        // launch(). Share their native weights, charge both proposal images.
        if (usable()) {
            tiered_ = tiered::Resident::build(
                {rows, width, tiered::Format::bf16, 2U * width, tiered::bf16_order, softcap},
                device_weights, {reinterpret_cast<const std::uint8_t*>(host.data()), host.size() * 2U},
                max_lanes, stream);
        }
    }

    ResidentScreen(detail::candidates::View candidates, unsigned rows, unsigned width, float softcap,
                   cudaStream_t stream, unsigned max_lanes) {
        if (!detail::candidates::valid(candidates, width) ||
            !plan::shape_supported(candidates.data, rows, width, softcap, plan::kPackedPlaneBits) ||
            max_lanes == 0U || max_lanes > plan::kMaxLanes) return;
        check(cudaStreamSynchronize(stream));
        const auto built = plan::read_packed_resident(candidates, rows, width, [](void* dst, const void* src, std::size_t n) {
            check(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
        });
        build(built, {nullptr, rows, width, softcap, candidates}, max_lanes);
    }

private:
    void build(const plan::ResidentPlan& built, HeadSpec head, unsigned max_lanes) {
        if (!built.usable) return;
        int device = 0;
        check(cudaGetDevice(&device));
        shared_limit_ = detail::shared_limit(device);
        if (plan::pass1_lanes(head.width, 1U, shared_limit_) == 0U) return;
        const auto& plane = built.plane;
        data_ = upload(plane.data.data(), plane.data.size());
        residual_ = upload(plane.residual.data(), plane.residual.size() * sizeof(float));
        amplitude_ = upload(plane.amplitude.data(), plane.amplitude.size() * sizeof(float));
        const auto layout = plan::lanes_layout(head.rows, kCapacity, max_lanes);
        scratch_ = allocate(layout.bytes);
        bytes_ = plane.bytes() + layout.bytes;
        max_lanes_ = max_lanes;
        view_ = plan::make_view(built, data_.get(), residual_.get(), amplitude_.get(), head.rows, head.width, plane.layout.bits);
        bound_ = built.bound;
        head_ = head;
        grids_ = default_grids(device);
        for (const bool second : {false, true}) {
            const auto prepare = [&](unsigned lanes) {
                const auto a = launch({}, lanes, head.width, second);
                check(prepare_pass1(a, resident_[second ? 1 : 0][form_index(a.pass1_lanes)]));
            };
            for (unsigned lanes = 1U; lanes <= max_lanes; lanes *= 2U) prepare(lanes);
            prepare(max_lanes);
        }
    }

public:
    [[nodiscard]] bool usable() const noexcept { return scratch_ != nullptr; }
    [[nodiscard]] const tiered::Resident* tiered() const noexcept { return tiered_.get(); }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return bytes_ + (tiered_ ? tiered_->device_bytes() : 0U); }
    [[nodiscard]] unsigned max_lanes() const noexcept { return max_lanes_; }
    void set_grids(const Grids& g) noexcept { grids_ = g; }
    [[nodiscard]] const Grids& grids() const noexcept { return grids_; }

    // The launch record of `lanes` activation rows (x + l * x_stride), for callers that bind the five stages themselves.
    // runner_up: candidates cover the second row too (launch_pick2 / enqueue<true>).
    [[nodiscard]] Launch launch(const float* x, unsigned lanes = 1U, unsigned x_stride = 0U,
                                bool runner_up = false) const noexcept {
        const unsigned per_group = plan::pass1_lanes(head_.width, lanes, shared_limit_);
        return {view_,
                bound_,
                head_,
                x,
                static_cast<std::uint8_t*>(scratch_.get()),
                kCapacity,
                lanes,
                lanes > 1U ? x_stride : head_.width,
                grids_,
                per_group,
                runner_up,
                resident_[runner_up ? 1 : 0][form_index(per_group)]};
    }

    // x: FP32 [width] (or lanes rows at x_stride floats) on the device. Same Pick per lane as the full head
    // (dense_bf16_fp32_r1 softcap + head_argmax) over the same rows.
    // fault (optional): where a failing enqueue stopped (head_screened::describe); a lane count outside
    // [1, max_lanes()] is a plan fault (lanes).
    template <class Emit>
    cudaError_t enqueue(const float* x, Emit emit, cudaStream_t stream, unsigned lanes = 1U, unsigned x_stride = 0U,
                        EnqueueFault* fault = nullptr) const {
        if (!usable()) return cudaErrorNotReady;
        if (lanes == 0U || lanes > max_lanes_) {
            if (fault) *fault = {Stage::plan, plan::LaunchFault::lanes, cudaErrorInvalidValue, cudaSuccess};
            return cudaErrorInvalidValue;
        }
        if (tiered_) {
            const auto pending = fault ? cudaPeekAtLastError() : cudaSuccess;
            const auto rc = tiered_->greedy(x, lanes, lanes == 1U ? head_.width : x_stride, emit, stream);
            if (fault && rc != cudaSuccess) *fault = {Stage::tiered_head, plan::LaunchFault::none, rc, pending};
            return rc;
        }
        return head_screened::enqueue(launch(x, lanes, x_stride), emit, stream, fault);
    }

    // Runner-up form: emit(lane, ha::Pick2) == the shared top-2 of the full head, per lane.
    template <class Emit>
    cudaError_t enqueue2(const float* x, Emit emit, cudaStream_t stream, unsigned lanes = 1U, unsigned x_stride = 0U) const {
        if (!usable()) return cudaErrorNotReady;
        if (lanes == 0U || lanes > max_lanes_) return cudaErrorInvalidValue;
        return head_screened::enqueue<true>(launch(x, lanes, x_stride, true), emit, stream);
    }

private:
    struct Free {
        void operator()(void* p) const noexcept { (void)cudaFree(p); }
    };
    using Device = std::unique_ptr<void, Free>;
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(std::string("screened head: ") + cudaGetErrorString(status));
    }
    static Device allocate(std::size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, bytes));
        return Device(p);
    }
    static Device upload(const void* host, std::size_t bytes) {
        auto device = allocate(bytes);
        check(cudaMemcpy(device.get(), host, bytes, cudaMemcpyHostToDevice));
        return device;
    }

    std::unique_ptr<tiered::Resident> tiered_;
    Device data_, residual_, amplitude_, scratch_;
    PlaneView view_{};
    sh::Bound bound_{};
    HeadSpec head_{};
    Grids grids_{};
    std::size_t bytes_ = 0;
    unsigned max_lanes_ = 0;
    std::size_t shared_limit_ = 48U * 1024U;
    // Pass-1 resident blocks per instantiation: [runner_up][log2 lanes per group], measured at load (0: not prepared).
    static constexpr unsigned kForms = 4U;  // 1, 2, 4, 8 lanes per group (plan::kMaxPass1Lanes)
    static_assert(plan::kMaxPass1Lanes == 1U << (kForms - 1U), "one resident entry per pass-1 lane form");
    static constexpr unsigned form_index(unsigned per_group) noexcept {
        unsigned i = 0U;
        while (i + 1U < kForms && (1U << i) < per_group) ++i;
        return i;
    }
    unsigned resident_[2][kForms] = {};
};

// Resident screen of one Q8_0 LM head (self-contained, header-only: no dependency on dense.cu or tiered_head_plan.cpp).
// Built once at load from resident Q8_0 rows; defaults to a 2-bit plane and supports softcap == 0 (identity transform).
class ResidentQ8Screen {
public:
    static constexpr unsigned kCapacity = plan::kCapacity;

    ResidentQ8Screen(const std::uint8_t* device_q8_data, std::size_t q8_row_bytes, unsigned rows, unsigned width,
                     float softcap, cudaStream_t stream, unsigned bits = 2U, unsigned max_lanes = 1U) {
        if (!plan::head_shape_supported(device_q8_data, rows, width, bits)) return;
        if (softcap != 0.0F && !(softcap > 0.0F && std::isfinite(softcap))) return;
        if (max_lanes == 0U || max_lanes > plan::kMaxLanes) return;
        if (width % 32U != 0U || q8_row_bytes < std::size_t{width / 32U} * 34U || q8_row_bytes % 2U != 0U) return;
        if (reinterpret_cast<std::uintptr_t>(device_q8_data) % 16U != 0U) return;
        if (q8_row_bytes > std::numeric_limits<std::size_t>::max() / rows) return;
        int device = 0;
        check(cudaGetDevice(&device));
        shared_limit_ = detail::shared_limit(device);
        if (plan::pass1_lanes(width, 1U, shared_limit_) == 0U) return;
        const std::size_t total = std::size_t{rows} * q8_row_bytes;
        std::vector<std::uint8_t> host(total);
        check(cudaMemcpyAsync(host.data(), device_q8_data, total, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        const auto built = plan::plan_resident_q8(host.data(), q8_row_bytes, rows, width, bits);
        host.clear();
        host.shrink_to_fit();
        if (!built.usable) return;
        const auto& plane = built.plane;
        data_ = upload(plane.data.data(), plane.data.size());
        residual_ = upload(plane.residual.data(), plane.residual.size() * sizeof(float));
        amplitude_ = upload(plane.amplitude.data(), plane.amplitude.size() * sizeof(float));
        const auto layout = plan::lanes_layout(rows, kCapacity, max_lanes);
        scratch_ = allocate(layout.bytes);
        bytes_ = plane.bytes() + layout.bytes;
        max_lanes_ = max_lanes;
        view_ = plan::make_view(built, data_.get(), residual_.get(), amplitude_.get(), rows, width, plane.layout.bits);
        bound_ = built.bound;
        head_ = HeadSpec{nullptr, rows, width, softcap, {}, device_q8_data, q8_row_bytes};
        grids_ = default_grids(device);
        for (const bool second : {false, true}) {
            const auto prepare = [&](unsigned lanes) {
                const auto a = launch({}, lanes, width, second);
                check(prepare_pass1(a, resident_[second ? 1 : 0][form_index(a.pass1_lanes)]));
            };
            for (unsigned lanes = 1U; lanes <= max_lanes; lanes *= 2U) prepare(lanes);
            prepare(max_lanes);
        }
    }

    [[nodiscard]] bool usable() const noexcept { return scratch_ != nullptr; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return bytes_; }
    [[nodiscard]] unsigned max_lanes() const noexcept { return max_lanes_; }
    [[nodiscard]] unsigned plane_bits() const noexcept { return view_.bits; }
    void set_grids(const Grids& g) noexcept { grids_ = g; }
    [[nodiscard]] const Grids& grids() const noexcept { return grids_; }

    [[nodiscard]] Launch launch(const float* x, unsigned lanes = 1U, unsigned x_stride = 0U,
                                bool runner_up = false) const noexcept {
        const unsigned per_group = plan::pass1_lanes(head_.width, lanes, shared_limit_);
        return {view_,
                bound_,
                head_,
                x,
                static_cast<std::uint8_t*>(scratch_.get()),
                kCapacity,
                lanes,
                lanes > 1U ? x_stride : head_.width,
                grids_,
                per_group,
                runner_up,
                resident_[runner_up ? 1 : 0][form_index(per_group)]};
    }

    template <class Emit>
    cudaError_t enqueue(const float* x, Emit emit, cudaStream_t stream, unsigned lanes = 1U, unsigned x_stride = 0U,
                        EnqueueFault* fault = nullptr) const {
        if (!usable()) return cudaErrorNotReady;
        if (lanes == 0U || lanes > max_lanes_) {
            if (fault) *fault = {Stage::plan, plan::LaunchFault::lanes, cudaErrorInvalidValue, cudaSuccess};
            return cudaErrorInvalidValue;
        }
        return head_screened::enqueue_q8(launch(x, lanes, x_stride), emit, stream, fault);
    }

    cudaError_t enqueue_draft(const float* x, const std::uint32_t* token_ids, std::uint32_t* out, unsigned out_stride,
                              std::uint32_t* next_token, cudaStream_t stream, unsigned lanes = 1U,
                              unsigned x_stride = 0U, EnqueueFault* fault = nullptr) const {
        if (!usable()) return cudaErrorNotReady;
        if (lanes == 0U || lanes > max_lanes_) {
            if (fault) *fault = {Stage::plan, plan::LaunchFault::lanes, cudaErrorInvalidValue, cudaSuccess};
            return cudaErrorInvalidValue;
        }
        // runner_up = true guarantees both top-1 and top-2 (plus close competitors) enter pass-2 for the
        // draft softmax probability estimate while keeping the argmax token exact.
        return head_screened::enqueue_q8_draft(launch(x, lanes, x_stride, true), token_ids, out, out_stride, next_token,
                                               stream, fault);
    }

private:
    struct Free {
        void operator()(void* p) const noexcept { (void)cudaFree(p); }
    };
    using Device = std::unique_ptr<void, Free>;
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(std::string("screened head: ") + cudaGetErrorString(status));
    }
    static Device allocate(std::size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, bytes));
        return Device(p);
    }
    static Device upload(const void* host, std::size_t bytes) {
        auto device = allocate(bytes);
        check(cudaMemcpy(device.get(), host, bytes, cudaMemcpyHostToDevice));
        return device;
    }

    Device data_, residual_, amplitude_, scratch_;
    PlaneView view_{};
    sh::Bound bound_{};
    HeadSpec head_{};
    Grids grids_{};
    std::size_t bytes_ = 0;
    unsigned max_lanes_ = 0;
    std::size_t shared_limit_ = 48U * 1024U;
    static constexpr unsigned kForms = 4U;
    static_assert(plan::kMaxPass1Lanes == 1U << (kForms - 1U), "one resident entry per pass-1 lane form");
    static constexpr unsigned form_index(unsigned per_group) noexcept {
        unsigned i = 0U;
        while (i + 1U < kForms && (1U << i) < per_group) ++i;
        return i;
    }
    unsigned resident_[2][kForms] = {};
};

}  // namespace strix::cuda::core::head_screened
