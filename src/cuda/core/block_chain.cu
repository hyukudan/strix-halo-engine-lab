// Shared CUDA device primitives for parallel block-drafter (DFly2) fusion, low-rank logit correction scoring,
// and scaled confidence input assembly. Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false.

#include "block_chain.cuh"

#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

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

// Exact IEEE binary32 magic-bias unpack + FMA dot of 8 offset-8 4-bit nibbles (q = nibble - 8 in [-8, +7]).
__device__ __forceinline__ float dot8_nibble_f32(std::uint32_t packed, float4 x0, float4 x1) {
    constexpr float kBias = 8388616.0F;
    const float q0 = __fsub_rn(__uint_as_float(0x4B000000U | (packed & 0xFU)), kBias);
    const float q1 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 4U) & 0xFU)), kBias);
    const float q2 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 8U) & 0xFU)), kBias);
    const float q3 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 12U) & 0xFU)), kBias);
    const float q4 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 16U) & 0xFU)), kBias);
    const float q5 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 20U) & 0xFU)), kBias);
    const float q6 = __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> 24U) & 0xFU)), kBias);
    const float q7 = __fsub_rn(__uint_as_float(0x4B000000U | (packed >> 28U)), kBias);
    float s = __fmul_rn(q0, x0.x);
    s = __fmaf_rn(q1, x0.y, s);
    s = __fmaf_rn(q2, x0.z, s);
    s = __fmaf_rn(q3, x0.w, s);
    s = __fmaf_rn(q4, x1.x, s);
    s = __fmaf_rn(q5, x1.y, s);
    s = __fmaf_rn(q6, x1.z, s);
    s = __fmaf_rn(q7, x1.w, s);
    return s;
}

__device__ __forceinline__ ::strix::head_argmax::Pick merge_shfl_xor(::strix::head_argmax::Pick p, unsigned d) {
    ::strix::head_argmax::Pick o;
    o.value = __shfl_xor_sync(0xffffffffU, p.value, d);
    o.index = __shfl_xor_sync(0xffffffffU, p.index, d);
    o.nonfinite = __shfl_xor_sync(0xffffffffU, p.nonfinite, d);
    return ::strix::head_argmax::merge(p, o);
}

// Single-warp reduction over `kWarps` (power-of-two <= 32) warp winners stored in shared memory.
// Valid in warp 0, lane 0.
template <unsigned kWarps>
__device__ __forceinline__ ::strix::head_argmax::Pick finish_warp_winners(
    const ::strix::head_argmax::Pick* s_warp, unsigned warp_lane) {
    static_assert(kWarps >= 1U && kWarps <= 32U && (kWarps & (kWarps - 1U)) == 0U);
    ::strix::head_argmax::Pick p = (warp_lane < kWarps) ? s_warp[warp_lane] : ::strix::head_argmax::Pick{};
#pragma unroll
    for (unsigned d = kWarps / 2U; d > 0U; d >>= 1U) {
        p = merge_shfl_xor(p, d);
    }
    return p;
}

template <LogitCorrWeightFormat Fmt>
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_partials_kernel(
    const float* __restrict__ base_logits_row, const std::uint8_t* __restrict__ lc_out,
    const float* __restrict__ lc_lat, float slot_scale, std::uint32_t vocab, std::uint32_t lc_rank,
    ::strix::head_argmax::Pick* __restrict__ partials) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kWarps = kThreads / 32U;
    constexpr unsigned kGroupLanes = 16U;
    constexpr unsigned kRowsPerBlock = kThreads / kGroupLanes;
    constexpr unsigned kMaxSharedLat = 512U;

    __shared__ __align__(16) float s_lat[kMaxSharedLat];
    __shared__ ::strix::head_argmax::Pick s_warp[kWarps];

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

    const std::size_t row_stride = [&]() -> std::size_t {
        if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
            return (static_cast<std::size_t>(lc_rank) / ::strix::weight::int4_g128::kGroupSize) *
                   ::strix::weight::int4_g128::kRowBlockBytes;
        } else if constexpr (Fmt == LogitCorrWeightFormat::q8_0) {
            return (static_cast<std::size_t>(lc_rank) / 32U) * 34U;
        } else {
            return static_cast<std::size_t>(lc_rank) * 2U;
        }
    }();

    ::strix::head_argmax::Pick best{};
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
                const std::uint32_t w0 = __ldg(reinterpret_cast<const std::uint32_t*>(blk0 + 4U) + lane);
                const float sc1 = __ldg(reinterpret_cast<const float*>(blk1));
                const std::uint32_t w1 = __ldg(reinterpret_cast<const std::uint32_t*>(blk1 + 4U) + lane);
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
                    if (!isfinite(s0)) {
                        ++best.nonfinite;
                    } else if (::strix::head_argmax::better(s0, row, best.value, best.index)) {
                        best.value = s0;
                        best.index = row;
                    }
                    const std::uint32_t row1 = row + grid_rows;
                    const float s1 = __ldg(base_logits_row + row1) + slot_scale * ::strix::numeric::round_to_bf16(a1);
                    if (!isfinite(s1)) {
                        ++best.nonfinite;
                    } else if (::strix::head_argmax::better(s1, row1, best.value, best.index)) {
                        best.value = s1;
                        best.index = row1;
                    }
                }
            }
            for (; row < vocab; row += grid_rows) {
                const std::uint8_t* const blk = lc_out + static_cast<std::size_t>(row) * row_stride;
                const float sc = __ldg(reinterpret_cast<const float*>(blk));
                const std::uint32_t w = __ldg(reinterpret_cast<const std::uint32_t*>(blk + 4U) + lane);
                float a = __fmul_rn(dot8_nibble_f32(w, x0, x1), sc);
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 8U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 4U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 2U, 16));
                a = __fadd_rn(a, __shfl_down_sync(half_mask, a, 1U, 16));
                if (lane == 0U) {
                    const float s = __ldg(base_logits_row + row) + slot_scale * ::strix::numeric::round_to_bf16(a);
                    if (!isfinite(s)) {
                        ++best.nonfinite;
                    } else if (::strix::head_argmax::better(s, row, best.value, best.index)) {
                        best.value = s;
                        best.index = row;
                    }
                }
            }
        } else {
            for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
                const std::uint8_t* const rptr = lc_out + static_cast<std::size_t>(row) * row_stride;
                float acc = 0.0F;
                for (std::uint32_t g = 0U; g < lc_rank; g += ::strix::weight::int4_g128::kGroupSize) {
                    const std::uint8_t* const blk =
                        rptr + static_cast<std::size_t>(g / ::strix::weight::int4_g128::kGroupSize) *
                                   ::strix::weight::int4_g128::kRowBlockBytes;
                    float scale;
                    std::uint32_t word;
                    if (aligned4) {
                        scale = __ldg(reinterpret_cast<const float*>(blk));
                        word = __ldg(reinterpret_cast<const std::uint32_t*>(blk + 4U) + lane);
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
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 8U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 4U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 2U, 16));
                acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 1U, 16));
                if (lane == 0U) {
                    const float delta = ::strix::numeric::round_to_bf16(acc);
                    const float score = __ldg(base_logits_row + row) + slot_scale * delta;
                    if (!isfinite(score)) {
                        ++best.nonfinite;
                    } else if (::strix::head_argmax::better(score, row, best.value, best.index)) {
                        best.value = score;
                        best.index = row;
                    }
                }
            }
        }
    } else {
        for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
            const std::uint8_t* const rptr = lc_out + static_cast<std::size_t>(row) * row_stride;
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
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 8U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 4U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 2U, 16));
            acc = __fadd_rn(acc, __shfl_down_sync(half_mask, acc, 1U, 16));
            if (lane == 0U) {
                const float delta = ::strix::numeric::round_to_bf16(acc);
                const float score = __ldg(base_logits_row + row) + slot_scale * delta;
                if (!isfinite(score)) {
                    ++best.nonfinite;
                } else if (::strix::head_argmax::better(score, row, best.value, best.index)) {
                    best.value = score;
                    best.index = row;
                }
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

__global__ __launch_bounds__(256) void full_vocab_lc_argmax_finish_kernel(
    const ::strix::head_argmax::Pick* __restrict__ partials, std::uint32_t count,
    std::uint32_t* __restrict__ out_token, std::uint32_t* __restrict__ out_status) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kWarps = kThreads / 32U;
    __shared__ ::strix::head_argmax::Pick s_warp[kWarps];
    const unsigned tid = static_cast<unsigned>(threadIdx.x);
    const unsigned warp = tid >> 5U;
    const unsigned warp_lane = tid & 31U;
    ::strix::head_argmax::Pick p{};
    for (std::uint32_t i = tid; i < count; i += kThreads) {
        p = ::strix::head_argmax::merge(p, partials[i]);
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
            *out_token = bad ? 0U : best.index;
            if (out_status != nullptr) {
                *out_status = bad ? 1U : 0U;
            }
        }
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

cudaError_t enqueue_full_vocab_lc_argmax(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         ::strix::head_argmax::Pick* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_status, cudaStream_t stream) {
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
    full_vocab_lc_argmax_finish_kernel<<<1U, 256U, 0, stream>>>(partials, blocks, out_token, out_status);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::block_chain
