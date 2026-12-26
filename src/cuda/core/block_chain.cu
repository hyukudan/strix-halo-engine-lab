// Shared CUDA device primitives for parallel block-drafter (DFly2) fusion, low-rank logit correction scoring,
// and scaled confidence input assembly. Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false.

#include "block_chain.cuh"
#include "int4_unpack.cuh"
#include "dense/row_dot.cuh"

#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace strix::cuda::core::block_chain {
namespace {

__global__ __launch_bounds__(256) void fuse_slots_bf16_kernel(
    float* __restrict__ x, const float* __restrict__ eh0, const float* __restrict__ gate0,
    const float* __restrict__ gate1, const float* __restrict__ gate2,
    std::uint32_t hidden, std::uint32_t slots) {
    const std::size_t total = static_cast<std::size_t>(slots) * hidden;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t slot = static_cast<std::uint32_t>(idx / hidden);
    const std::uint32_t col = static_cast<std::uint32_t>(idx % hidden);
    const float* const gate = slot == 0U ? gate0 : (slot == 1U ? gate1 : gate2);
    const float term = ::strix::numeric::round_to_bf16(gate[col] * eh0[col]);
    x[idx] = ::strix::numeric::round_to_bf16(x[idx] + term);
}

__global__ __launch_bounds__(256) void logit_correction_combine_bf16_kernel(
    const float* __restrict__ base_logits_row, const std::uint32_t* __restrict__ cand_ids,
    const float* raw_deltas, float slot_scale, std::uint32_t vocab, std::uint32_t cand, float* out_scores) {
    const std::uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= cand) return;
    const std::uint32_t id = cand_ids[q];
    const float base = id < vocab ? base_logits_row[id] : __uint_as_float(0x7fc00000U);
    const float delta = ::strix::numeric::round_to_bf16(raw_deltas[q]);
    out_scores[q] = base + slot_scale * delta;
}

__global__ __launch_bounds__(256) void concat_scaled_bf16_kernel(
    const float* __restrict__ y, const float* __restrict__ lc_lat, float slot_scale,
    std::uint32_t hidden, std::uint32_t lc_rank, float* __restrict__ out) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t total = hidden + lc_rank;
    if (i >= total) return;
    if (i < hidden) out[i] = y[i];
    else out[i] = ::strix::numeric::round_to_bf16(slot_scale * lc_lat[i - hidden]);
}

constexpr unsigned blocks_for(std::size_t n) noexcept {
    return static_cast<unsigned>((n + 255U) / 256U);
}

using int4_detail::dot8_nibble_f32;

// A 68-byte group rotates payload alignment by four bytes each row.
// Adjacent quartets consume consecutive vectors without crossing the payload.
__device__ __forceinline__ unsigned load_int4_word(const std::uint8_t* blk, unsigned lane) {
    const auto* payload = blk + sizeof(float);
    if ((reinterpret_cast<std::uintptr_t>(payload) & 15U) == 0U) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(payload) + lane / 4U);
        return (lane & 2U) ? ((lane & 1U) ? v.w : v.z) : ((lane & 1U) ? v.y : v.x);
    }
    return __ldg(reinterpret_cast<const unsigned*>(payload) + lane);
}

__device__ __forceinline__ ::strix::head_argmax::Pick merge_shfl_xor(::strix::head_argmax::Pick p, unsigned d) {
    ::strix::head_argmax::Pick o;
    o.value = __shfl_xor_sync(0xffffffffU, p.value, d);
    o.index = __shfl_xor_sync(0xffffffffU, p.index, d);
    o.nonfinite = __shfl_xor_sync(0xffffffffU, p.nonfinite, d);
    return ::strix::head_argmax::merge(p, o);
}

using ::strix::head_argmax::Pick;

template <class P>
__device__ __forceinline__ void insert(P& p, float v, std::uint32_t id) {
    if (!isfinite(v)) {
        ++p.nonfinite;
    } else if (::strix::head_argmax::better(v, id, p.value, p.index)) {
        if constexpr (std::is_same_v<P, LcTop2Partial>) {
            p.second_value = p.value;
            p.second_index = p.index;
        }
        p.value = v;
        p.index = id;
    } else if constexpr (std::is_same_v<P, LcTop2Partial>) {
        if (::strix::head_argmax::better(v, id, p.second_value, p.second_index)) {
            p.second_value = v;
            p.second_index = id;
        }
    }
}

// Each butterfly step combines disjoint sets. Only the losing maximum and
// the winning side's runner-up can finish second.
__device__ __forceinline__ LcTop2Partial merge(LcTop2Partial a, LcTop2Partial b) {
    if (::strix::head_argmax::better(b.value, b.index, a.value, a.index)) {
        const auto tmp = a;
        a = b;
        b = tmp;
    }
    a.nonfinite += b.nonfinite;
    if (::strix::head_argmax::better(b.value, b.index, a.second_value, a.second_index)) {
        a.second_value = b.value;
        a.second_index = b.index;
    }
    return a;
}

__device__ __forceinline__ LcTop2Partial merge_shfl_xor(LcTop2Partial p, unsigned d) {
    LcTop2Partial o;
    o.value = __shfl_xor_sync(0xffffffffU, p.value, d);
    o.index = __shfl_xor_sync(0xffffffffU, p.index, d);
    o.nonfinite = __shfl_xor_sync(0xffffffffU, p.nonfinite, d);
    o.second_value = __shfl_xor_sync(0xffffffffU, p.second_value, d);
    o.second_index = __shfl_xor_sync(0xffffffffU, p.second_index, d);
    return merge(p, o);
}

// Lane contribution before the 16-lane LC reduction, shared with gathered rows.
template <LogitCorrWeightFormat Fmt>
__device__ __forceinline__ float lc_dot(const std::uint8_t* rptr, const float* lat,
                                        std::uint32_t lc_rank, unsigned lane, bool aligned4,
                                        bool shared_lat, const std::uint8_t* lc_out) {
    constexpr unsigned kGroupLanes = 16U;
    if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
        float acc = 0.0F;
        const bool lat_aligned16 = shared_lat || ((reinterpret_cast<std::uintptr_t>(lat) & 15U) == 0U);
        for (std::uint32_t g = 0U; g < lc_rank; g += ::strix::weight::int4_g128::kGroupSize) {
            const std::uint8_t* const blk =
                rptr + static_cast<std::size_t>(g / ::strix::weight::int4_g128::kGroupSize) *
                           ::strix::weight::int4_g128::kRowBlockBytes;
            float scale;
            std::uint32_t word;
            if (aligned4) {
                scale = __ldg(reinterpret_cast<const float*>(blk));
                word = load_int4_word(blk, lane);
            } else {
                const std::uint32_t scale_bits =
                    static_cast<std::uint32_t>(blk[0]) | (static_cast<std::uint32_t>(blk[1]) << 8U) |
                    (static_cast<std::uint32_t>(blk[2]) << 16U) | (static_cast<std::uint32_t>(blk[3]) << 24U);
                scale = __uint_as_float(scale_bits);
                const std::uint8_t* const wp = blk + 4U + static_cast<std::size_t>(lane) * 4U;
                word = static_cast<std::uint32_t>(wp[0]) | (static_cast<std::uint32_t>(wp[1]) << 8U) |
                       (static_cast<std::uint32_t>(wp[2]) << 16U) | (static_cast<std::uint32_t>(wp[3]) << 24U);
            }
            const std::uint32_t c0 = g + lane * 8U;
            float4 x0, x1;
            if (lat_aligned16) {
                const float4* const lp4 = reinterpret_cast<const float4*>(lat + c0);
                x0 = lp4[0];
                x1 = lp4[1];
            } else {
                x0 = make_float4(lat[c0 + 0U], lat[c0 + 1U], lat[c0 + 2U], lat[c0 + 3U]);
                x1 = make_float4(lat[c0 + 4U], lat[c0 + 5U], lat[c0 + 6U], lat[c0 + 7U]);
            }
            acc = __fmaf_rn(dot8_nibble_f32(word, x0, x1), scale, acc);
        }
        return acc;
    } else {
        float acc = 0.0F;
        if constexpr (Fmt == LogitCorrWeightFormat::q8_0) {
            const bool aligned2 = ((reinterpret_cast<std::uintptr_t>(lc_out) & 1U) == 0U);
            for (std::uint32_t g = 0U; g < lc_rank; g += 32U) {
                const std::uint8_t* const blk = rptr + static_cast<std::size_t>(g / 32U) * 34U;
                const std::uint16_t d_bits = aligned2
                    ? __ldg(reinterpret_cast<const std::uint16_t*>(blk))
                    : ::strix::weight::int4_g128::read_u16_le(blk);
                const float d = __half2float(__ushort_as_half(d_bits));
                const std::uint32_t c0 = g + lane * 2U;
                float gsum;
                if (aligned2) {
                    const std::uint16_t q2 = __ldg(reinterpret_cast<const std::uint16_t*>(blk + 2U) + lane);
                    const float q0 = static_cast<float>(static_cast<std::int8_t>(q2 & 0xFFU));
                    const float q1 = static_cast<float>(static_cast<std::int8_t>(q2 >> 8U));
                    gsum = __fmaf_rn(q1, lat[c0 + 1U], __fmul_rn(q0, lat[c0]));
                } else {
                    const auto* const qs = reinterpret_cast<const std::int8_t*>(blk + 2U);
                    gsum = __fmaf_rn(static_cast<float>(qs[lane * 2U + 1U]), lat[c0 + 1U],
                                     __fmul_rn(static_cast<float>(qs[lane * 2U]), lat[c0]));
                }
                acc = __fmaf_rn(gsum, d, acc);
            }
        } else {
            const auto* const brow = reinterpret_cast<const std::uint16_t*>(rptr);
            for (std::uint32_t c = lane; c < lc_rank; c += kGroupLanes) {
                const float w = __uint_as_float(static_cast<std::uint32_t>(__ldg(brow + c)) << 16U);
                acc = __fmaf_rn(w, lat[c], acc);
            }
        }
        return acc;
    }
}

template <LogitCorrWeightFormat Fmt>
__device__ __forceinline__ std::size_t lc_stride(std::uint32_t lc_rank) {
    if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
        return (static_cast<std::size_t>(lc_rank) / ::strix::weight::int4_g128::kGroupSize) *
               ::strix::weight::int4_g128::kRowBlockBytes;
    } else if constexpr (Fmt == LogitCorrWeightFormat::q8_0) {
        return (static_cast<std::size_t>(lc_rank) / 32U) * 34U;
    } else {
        return static_cast<std::size_t>(lc_rank) * 2U;
    }
}

// Single-warp reduction over `kWarps` (power-of-two <= 32) warp winners stored in shared memory.
// Valid in warp 0, lane 0.
template <unsigned kWarps, class P>
__device__ __forceinline__ P finish_warp_winners(
    const P* s_warp, unsigned warp_lane) {
    static_assert(kWarps >= 1U && kWarps <= 32U && (kWarps & (kWarps - 1U)) == 0U);
    P p = (warp_lane < kWarps) ? s_warp[warp_lane] : P{};
#pragma unroll
    for (unsigned d = kWarps / 2U; d > 0U; d >>= 1U) {
        p = merge_shfl_xor(p, d);
    }
    return p;
}

template <LogitCorrWeightFormat Fmt, class P>
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_partials_kernel(
    const float* __restrict__ base_logits_row, const std::uint8_t* __restrict__ lc_out,
    const float* __restrict__ lc_lat, float slot_scale, std::uint32_t vocab, std::uint32_t lc_rank,
    P* __restrict__ partials) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kWarps = kThreads / 32U;
    constexpr unsigned kGroupLanes = 16U;
    constexpr unsigned kRowsPerBlock = kThreads / kGroupLanes;
    constexpr unsigned kMaxSharedLat = 512U;

    __shared__ __align__(16) float s_lat[kMaxSharedLat];
    __shared__ P s_warp[kWarps];

    const bool use_shared_lat = lc_rank <= kMaxSharedLat;
    if (use_shared_lat) {
        for (std::uint32_t c = threadIdx.x; c < lc_rank; c += kThreads) {
            s_lat[c] = lc_lat[c];
        }
        __syncthreads();
    }
    const float* const lat = use_shared_lat ? s_lat : lc_lat;

    const unsigned group = static_cast<unsigned>(threadIdx.x) / kGroupLanes;
    const unsigned lane = static_cast<unsigned>(threadIdx.x) % kGroupLanes;
    const unsigned half_mask = (threadIdx.x & 16U) ? 0xFFFF0000U : 0x0000FFFFU;

    const auto row_stride = lc_stride<Fmt>(lc_rank);
    P best{};
    const std::uint32_t grid_rows = gridDim.x * kRowsPerBlock;

    if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
        const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(lc_out) & 3U) == 0U);
        const bool lat_aligned16 = use_shared_lat || ((reinterpret_cast<std::uintptr_t>(lat) & 15U) == 0U);
        // Common DFly2 fast path: lc_rank == 128 (1 group/row) -> keep lane's 8 lat floats in registers!
        if (lc_rank == ::strix::weight::int4_g128::kGroupSize && aligned4 && lat_aligned16) {
            const float4* const lat4 = reinterpret_cast<const float4*>(lat);
            const float4 x0 = lat4[lane * 2U];
            const float4 x1 = lat4[lane * 2U + 1U];
            std::uint32_t row = blockIdx.x * kRowsPerBlock + group;
            // Unroll 2 rows in flight per half-warp for 2x L2 MLP.
            for (; row + grid_rows < vocab; row += 2U * grid_rows) {
                const std::uint8_t* const blk0 = lc_out + static_cast<std::size_t>(row) * row_stride;
                const std::uint8_t* const blk1 = lc_out + static_cast<std::size_t>(row + grid_rows) * row_stride;
                const float sc0 = __ldg(reinterpret_cast<const float*>(blk0));
                const std::uint32_t w0 = load_int4_word(blk0, lane);
                const float sc1 = __ldg(reinterpret_cast<const float*>(blk1));
                const std::uint32_t w1 = load_int4_word(blk1, lane);
                float a0 = __fmul_rn(dot8_nibble_f32(w0, x0, x1), sc0);
                float a1 = __fmul_rn(dot8_nibble_f32(w1, x0, x1), sc1);
                a0 = __fadd_rn(a0, __shfl_down_sync(half_mask, a0, 8U, 16));
                a0 = __fadd_rn(a0, __shfl_down_sync(half_mask, a0, 4U, 16));
                a0 = __fadd_rn(a0, __shfl_down_sync(half_mask, a0, 2U, 16));
                a0 = __fadd_rn(a0, __shfl_down_sync(half_mask, a0, 1U, 16));
                a1 = __fadd_rn(a1, __shfl_down_sync(half_mask, a1, 8U, 16));
                a1 = __fadd_rn(a1, __shfl_down_sync(half_mask, a1, 4U, 16));
                a1 = __fadd_rn(a1, __shfl_down_sync(half_mask, a1, 2U, 16));
                a1 = __fadd_rn(a1, __shfl_down_sync(half_mask, a1, 1U, 16));
                if (lane == 0U) {
                    const float s0 = __ldg(base_logits_row + row) + slot_scale * ::strix::numeric::round_to_bf16(a0);
                    insert(best, s0, row);
                    const std::uint32_t row1 = row + grid_rows;
                    const float s1 = __ldg(base_logits_row + row1) + slot_scale * ::strix::numeric::round_to_bf16(a1);
                    insert(best, s1, row1);
                }
            }
            for (; row < vocab; row += grid_rows) {
                const std::uint8_t* const blk = lc_out + static_cast<std::size_t>(row) * row_stride;
                const float sc = __ldg(reinterpret_cast<const float*>(blk));
                const std::uint32_t w = load_int4_word(blk, lane);
                float a = __fmul_rn(dot8_nibble_f32(w, x0, x1), sc);
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 8U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 4U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 2U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 1U, 16));
                if (lane == 0U) {
                    const float s = __ldg(base_logits_row + row) + slot_scale * ::strix::numeric::round_to_bf16(a);
                    insert(best, s, row);
                }
            }
        } else {
            for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
                const std::uint8_t* const rptr = lc_out + static_cast<std::size_t>(row) * row_stride;
                float acc = lc_dot<Fmt>(rptr, lat, lc_rank, lane, aligned4, use_shared_lat, lc_out);
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 8U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 4U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 2U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 1U, 16));
                if (lane == 0U) {
                    const float delta = ::strix::numeric::round_to_bf16(acc);
                    const float score = __ldg(base_logits_row + row) + slot_scale * delta;
                    insert(best, score, row);
                }
            }
        }
    } else {
        for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
            const std::uint8_t* const rptr = lc_out + static_cast<std::size_t>(row) * row_stride;
            float acc = lc_dot<Fmt>(rptr, lat, lc_rank, lane, false, false, lc_out);
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 8U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 4U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 2U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 1U, 16));
            if (lane == 0U) {
                const float delta = ::strix::numeric::round_to_bf16(acc);
                const float score = __ldg(base_logits_row + row) + slot_scale * delta;
                insert(best, score, row);
            }
        }
    }

    // Each 32-lane warp holds two 16-lane row-group winners at warp lanes 0 and 16 (other lanes hold identity Pick{}).
    const unsigned warp = static_cast<unsigned>(threadIdx.x) >> 5U;
    const unsigned warp_lane = static_cast<unsigned>(threadIdx.x) & 31U;
    best = merge_shfl_xor(best, 16U);
    if (warp_lane == 0U) s_warp[warp] = best;
    __syncthreads();
    if (warp == 0U) {
        const auto winner = finish_warp_winners<kWarps>(s_warp, warp_lane);
        if (warp_lane == 0U) partials[blockIdx.x] = winner;
    }
}

template <class P>
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_finish_kernel(
    const P* __restrict__ partials, std::uint32_t count,
    std::uint32_t* __restrict__ out_token, std::uint32_t* __restrict__ out_status,
    std::uint32_t* out_second = nullptr, float* out_gap = nullptr) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kWarps = kThreads / 32U;
    __shared__ P s_warp[kWarps];
    const unsigned tid = static_cast<unsigned>(threadIdx.x);
    const unsigned warp = tid >> 5U;
    const unsigned warp_lane = tid & 31U;
    P p{};
    for (std::uint32_t i = tid; i < count; i += kThreads) {
        p = merge(p, partials[i]);
    }
#pragma unroll
    for (unsigned d = 16U; d > 0U; d >>= 1U) {
        p = merge_shfl_xor(p, d);
    }
    if (warp_lane == 0U) s_warp[warp] = p;
    __syncthreads();
    if (warp == 0U) {
        const auto best = finish_warp_winners<kWarps>(s_warp, warp_lane);
        if (warp_lane == 0U) {
            const bool bad = (best.nonfinite != 0U) || (best.index == ::strix::head_argmax::kNone);
            if constexpr (std::is_same_v<P, LcTop2Partial>) {
                *out_second = bad ? 0U : best.second_index;
                *out_gap = bad ? 0.0F : __fsub_rn(best.value, best.second_value);
            }
            *out_token = bad ? 0U : best.index;
            if (out_status != nullptr) {
                *out_status = bad ? 1U : 0U;
            }
        }
    }
}

// One warp per candidate, eight candidates per partial. Reuse the dense FP32
// head's lane order and the full-vocabulary LC half-warp order.
template <LogitCorrWeightFormat Fmt>
__global__ __launch_bounds__(256) void rescore_top64_lc_kernel(
    const std::uint32_t* ids, const std::uint16_t* weight, const float* y,
    const std::uint8_t* lc_out, const float* lc_lat, float slot_scale, std::uint32_t vocab,
    std::uint32_t hidden, std::uint32_t lc_rank, std::uint32_t k, Pick* partials) {
    __shared__ Pick winners[8];
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned q = blockIdx.x * 8U + warp;
    Pick p{};
    if (q < k) {
        const auto id = ids[q];
        if (id >= vocab) {
            p.nonfinite = 1U;
        } else {
            float acc[1][1]{};
            ::strix::cuda_core::row_dot::dot_bf16<1, 1>(
                weight + static_cast<std::size_t>(id) * hidden, hidden, y, hidden, 1U,
                static_cast<int>(lane), acc);
            const float base = ::strix::cuda_core::warp_sum_xor(acc[0][0]);
            if (lane < 16U) {
                const auto* row = lc_out + id * lc_stride<Fmt>(lc_rank);
                float delta = lc_dot<Fmt>(row, lc_lat, lc_rank, lane,
                                          (reinterpret_cast<std::uintptr_t>(row) & 3U) == 0U,
                                          false, lc_out);
#pragma unroll
                for (unsigned d = 8U; d; d >>= 1U)
                    delta = __fadd_rn(delta, __shfl_down_sync(0xffffU, delta, d, 16));
                if (lane == 0U) insert(p, __fadd_rn(base, __fmul_rn(slot_scale, delta)), id);
            }
        }
    }
    if (lane == 0U) winners[warp] = p;
    __syncthreads();
    if (warp == 0U) {
        const auto best = finish_warp_winners<8>(winners, lane);
        if (lane == 0U) partials[blockIdx.x] = best;
    }
}

}  // namespace

cudaError_t enqueue_fuse_slots_bf16(float* x, const float* eh0, const float* gate0, const float* gate1,
                                    const float* gate2, std::uint32_t hidden, std::uint32_t slots,
                                    cudaStream_t stream) {
    if (slots == 0U || hidden == 0U) return cudaSuccess;
    if (slots > 3U || x == nullptr || eh0 == nullptr || gate0 == nullptr ||
        (slots > 1U && gate1 == nullptr) || (slots > 2U && gate2 == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const std::size_t total = static_cast<std::size_t>(slots) * hidden;
    fuse_slots_bf16_kernel<<<blocks_for(total), 256U, 0, stream>>>(x, eh0, gate0, gate1, gate2, hidden, slots);
    return cudaGetLastError();
}

cudaError_t enqueue_logit_correction_combine_bf16(const float* base_logits_row, const std::uint32_t* cand_ids,
                                                  const float* raw_deltas, float slot_scale, std::uint32_t vocab,
                                                  std::uint32_t cand, float* out_scores, cudaStream_t stream) {
    if (cand == 0U) return cudaSuccess;
    if (base_logits_row == nullptr || cand_ids == nullptr || raw_deltas == nullptr || out_scores == nullptr) {
        return cudaErrorInvalidValue;
    }
    logit_correction_combine_bf16_kernel<<<blocks_for(cand), 256U, 0, stream>>>(
        base_logits_row, cand_ids, raw_deltas, slot_scale, vocab, cand, out_scores);
    return cudaGetLastError();
}

cudaError_t enqueue_concat_scaled_bf16(const float* y, const float* lc_lat, float slot_scale,
                                       std::uint32_t hidden, std::uint32_t lc_rank, float* out,
                                       cudaStream_t stream) {
    const std::size_t total = static_cast<std::size_t>(hidden) + lc_rank;
    if (total == 0U) return cudaSuccess;
    if ((hidden > 0U && y == nullptr) || (lc_rank > 0U && lc_lat == nullptr) || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    concat_scaled_bf16_kernel<<<blocks_for(total), 256U, 0, stream>>>(y, lc_lat, slot_scale, hidden, lc_rank, out);
    return cudaGetLastError();
}

template <class P>
static cudaError_t launch_full_vocab(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         P* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_status, cudaStream_t stream,
                                         std::uint32_t* out_second, float* out_gap) {
    if (vocab == 0U || lc_rank == 0U || base_logits_row == nullptr || lc_out == nullptr || lc_lat == nullptr ||
        partials == nullptr || out_token == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (format == LogitCorrWeightFormat::int4_g128 &&
        (lc_rank % ::strix::weight::int4_g128::kGroupSize) != 0U) {
        return cudaErrorInvalidValue;
    }
    if (format == LogitCorrWeightFormat::q8_0 && (lc_rank % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t needed = (vocab + 15U) / 16U;
    const std::uint32_t blocks = needed < kFullLogitCorrMaxBlocks ? needed : kFullLogitCorrMaxBlocks;
    switch (format) {
    case LogitCorrWeightFormat::int4_g128:
        full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::int4_g128>
            <<<blocks, 256U, 0, stream>>>(base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank, partials);
        break;
    case LogitCorrWeightFormat::q8_0:
        full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::q8_0>
            <<<blocks, 256U, 0, stream>>>(base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank, partials);
        break;
    case LogitCorrWeightFormat::bf16:
        full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::bf16>
            <<<blocks, 256U, 0, stream>>>(base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank, partials);
        break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    full_vocab_lc_argmax_finish_kernel<<<1U, 256U, 0, stream>>>(partials, blocks, out_token, out_status, out_second, out_gap);
    return cudaGetLastError();
}

cudaError_t enqueue_full_vocab_lc_argmax(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         ::strix::head_argmax::Pick* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_status, cudaStream_t stream) {
    return launch_full_vocab(base_logits_row, lc_out, format, lc_lat, slot_scale, vocab, lc_rank,
                             partials, out_token, out_status, stream, nullptr, nullptr);
}

cudaError_t enqueue_full_vocab_lc_top2(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         LcTop2Partial* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_second, float* out_gap,
                                         std::uint32_t* out_status, cudaStream_t stream) {
    if (vocab < 2U || vocab > 0xffffffffU - 2U * 16U * kFullLogitCorrMaxBlocks ||
        lc_rank > 0xffffffffU - 127U || !out_second || !out_gap ||
        (format == LogitCorrWeightFormat::bf16 && (reinterpret_cast<std::uintptr_t>(lc_out) & 1U)) ||
        (format != LogitCorrWeightFormat::bf16 && format != LogitCorrWeightFormat::q8_0 &&
         format != LogitCorrWeightFormat::int4_g128)) return cudaErrorInvalidValue;
    return launch_full_vocab(base_logits_row, lc_out, format, lc_lat, slot_scale, vocab, lc_rank,
                             partials, out_token, out_status, stream, out_second, out_gap);
}

cudaError_t enqueue_rescore_top64_lc(
    const std::uint32_t* ids, const std::uint16_t* weight, const float* y,
    const std::uint8_t* lc_out, LogitCorrWeightFormat format, const float* lc_lat,
    float slot_scale, std::uint32_t vocab, std::uint32_t hidden, std::uint32_t lc_rank,
    std::uint32_t k, ::strix::head_argmax::Pick* partials, std::uint32_t* out_token,
    std::uint32_t* out_status, cudaStream_t stream) {
    if (!ids || !weight || !y || !lc_out || !lc_lat || !partials || !out_token ||
        !vocab || !hidden || hidden % 8U || !lc_rank || lc_rank > 0xffffffffU - 127U || !k || k > 64U ||
        ((reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(y)) & 15U))
        return cudaErrorInvalidValue;
    const auto blocks = (k + 7U) / 8U;
    const auto launch = [&]<LogitCorrWeightFormat Fmt>() {
        rescore_top64_lc_kernel<Fmt><<<blocks, 256U, 0, stream>>>(
            ids, weight, y, lc_out, lc_lat, slot_scale, vocab, hidden, lc_rank, k, partials);
    };
    switch (format) {
    case LogitCorrWeightFormat::int4_g128:
        if (lc_rank % ::strix::weight::int4_g128::kGroupSize) return cudaErrorInvalidValue;
        launch.operator()<LogitCorrWeightFormat::int4_g128>();
        break;
    case LogitCorrWeightFormat::q8_0:
        if (lc_rank % 32U) return cudaErrorInvalidValue;
        launch.operator()<LogitCorrWeightFormat::q8_0>();
        break;
    case LogitCorrWeightFormat::bf16:
        if (reinterpret_cast<std::uintptr_t>(lc_out) & 1U) return cudaErrorInvalidValue;
        launch.operator()<LogitCorrWeightFormat::bf16>();
        break;
    default: return cudaErrorInvalidValue;
    }
    if (const auto e = cudaGetLastError(); e != cudaSuccess) return e;
    full_vocab_lc_argmax_finish_kernel<<<1U, 256U, 0, stream>>>(partials, blocks, out_token, out_status);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::block_chain
