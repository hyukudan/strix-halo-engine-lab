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

template <LogitCorrWeightFormat Fmt>
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_partials_kernel(
    const float* __restrict__ base_logits_row, const std::uint8_t* __restrict__ lc_out,
    const float* __restrict__ lc_lat, float slot_scale, std::uint32_t vocab, std::uint32_t lc_rank,
    ::strix::head_argmax::Pick* __restrict__ partials) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kGroupLanes = 16U;
    constexpr unsigned kRowsPerBlock = kThreads / kGroupLanes;
    constexpr unsigned kMaxSharedLat = 512U;

    __shared__ float s_lat[kMaxSharedLat];
    __shared__ ::strix::head_argmax::Pick s_part[kRowsPerBlock];

    const bool use_shared_lat = lc_rank <= kMaxSharedLat;
    if (use_shared_lat) {
        for (std::uint32_t c = threadIdx.x; c < lc_rank; c += kThreads) {
            s_lat[c] = lc_lat[c];
        }
    }
    __syncthreads();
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
    for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
        const std::uint8_t* const rptr = lc_out + static_cast<std::size_t>(row) * row_stride;
        float acc = 0.0F;
        if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
            for (std::uint32_t g = 0U; g < lc_rank; g += ::strix::weight::int4_g128::kGroupSize) {
                const std::uint8_t* const blk =
                    rptr + static_cast<std::size_t>(g / ::strix::weight::int4_g128::kGroupSize) *
                               ::strix::weight::int4_g128::kRowBlockBytes;
                const std::uint32_t scale_bits =
                    static_cast<std::uint32_t>(blk[0]) | (static_cast<std::uint32_t>(blk[1]) << 8U) |
                    (static_cast<std::uint32_t>(blk[2]) << 16U) | (static_cast<std::uint32_t>(blk[3]) << 24U);
                const float scale = __uint_as_float(scale_bits);
                const std::uint8_t* const wp = blk + 4U + static_cast<std::size_t>(lane) * 4U;
                const std::uint32_t word =
                    static_cast<std::uint32_t>(wp[0]) | (static_cast<std::uint32_t>(wp[1]) << 8U) |
                    (static_cast<std::uint32_t>(wp[2]) << 16U) | (static_cast<std::uint32_t>(wp[3]) << 24U);
                const std::uint32_t c0 = g + lane * 8U;
                float gsum = 0.0F;
#pragma unroll
                for (unsigned j = 0U; j < 8U; ++j) {
                    const int q = ::strix::weight::int4_g128::decode_nibble(word, j);
                    gsum = gsum + static_cast<float>(q) * lat[c0 + j];
                }
                acc = acc + gsum * scale;
            }
        } else if constexpr (Fmt == LogitCorrWeightFormat::q8_0) {
            for (std::uint32_t g = 0U; g < lc_rank; g += 32U) {
                const std::uint8_t* const blk = rptr + static_cast<std::size_t>(g / 32U) * 34U;
                const std::uint16_t d_bits = ::strix::weight::int4_g128::read_u16_le(blk);
                const float d = __half2float(__ushort_as_half(d_bits));
                const auto* const qs = reinterpret_cast<const std::int8_t*>(blk + 2U);
                const std::uint32_t c0 = g + lane * 2U;
                const float gsum = static_cast<float>(qs[lane * 2U]) * lat[c0] +
                                   static_cast<float>(qs[lane * 2U + 1U]) * lat[c0 + 1U];
                acc = acc + gsum * d;
            }
        } else {
            const auto* const brow = reinterpret_cast<const std::uint16_t*>(rptr);
            for (std::uint32_t c = lane; c < lc_rank; c += kGroupLanes) {
                const float w = __uint_as_float(static_cast<std::uint32_t>(brow[c]) << 16U);
                acc = acc + w * lat[c];
            }
        }
        acc = acc + __shfl_down_sync(half_mask, acc, 8U, 16);
        acc = acc + __shfl_down_sync(half_mask, acc, 4U, 16);
        acc = acc + __shfl_down_sync(half_mask, acc, 2U, 16);
        acc = acc + __shfl_down_sync(half_mask, acc, 1U, 16);
        if (lane == 0U) {
            const float delta = ::strix::numeric::round_to_bf16(acc);
            const float score = base_logits_row[row] + slot_scale * delta;
            if (!isfinite(score)) {
                ++best.nonfinite;
            } else if (::strix::head_argmax::better(score, row, best.value, best.index)) {
                best.value = score;
                best.index = row;
            }
        }
    }

    if (lane == 0U) s_part[group] = best;
    __syncthreads();
    for (unsigned stride = kRowsPerBlock / 2U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            s_part[threadIdx.x] = ::strix::head_argmax::merge(s_part[threadIdx.x], s_part[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) partials[blockIdx.x] = s_part[0];
}

__global__ __launch_bounds__(256) void full_vocab_lc_argmax_finish_kernel(
    const ::strix::head_argmax::Pick* __restrict__ partials, std::uint32_t count,
    std::uint32_t* __restrict__ out_token, std::uint32_t* __restrict__ out_status) {
    __shared__ ::strix::head_argmax::Pick s_part[256];
    const unsigned tid = static_cast<unsigned>(threadIdx.x);
    ::strix::head_argmax::Pick p{};
    for (std::uint32_t i = tid; i < count; i += 256U) {
        p = ::strix::head_argmax::merge(p, partials[i]);
    }
    s_part[tid] = p;
    __syncthreads();
    for (unsigned stride = 128U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            s_part[tid] = ::strix::head_argmax::merge(s_part[tid], s_part[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        const auto best = s_part[0];
        const bool bad = (best.nonfinite != 0U) || (best.index == ::strix::head_argmax::kNone);
        *out_token = bad ? 0U : best.index;
        if (out_status != nullptr) {
            *out_status = bad ? 1U : 0U;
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
