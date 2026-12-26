#pragma once

// Shared HIP device primitives for parallel block-drafter fusion, low-rank logit correction scoring, and
// scaled confidence input assembly (home: src/spec/block, shared across block-drafting families).
// Arithmetic matches the host reference (strix/spec/block/block_chain.hpp) using strix::numeric::round_to_bf16.
#include "core/tp_join.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::spec::block_chain {

// Fuses slots 0 .. slots-1 (slots <= 3) in one launch:
//   x[slot * hidden + col] = round_to_bf16(x[slot * hidden + col] + round_to_bf16(gate[slot][col] * eh0[col]))
__global__ void fuse_slots_bf16_kernel(float* __restrict__ x, const float* __restrict__ eh0,
                                       const float* __restrict__ gate0, const float* __restrict__ gate1,
                                       const float* __restrict__ gate2, std::uint32_t hidden, std::uint32_t slots) {
    const std::size_t total = std::size_t{slots} * hidden;
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t slot = static_cast<std::uint32_t>(idx / hidden);
    const std::uint32_t col = static_cast<std::uint32_t>(idx % hidden);
    const float* const gate = slot == 0U ? gate0 : (slot == 1U ? gate1 : gate2);
    const float term = ::strix::numeric::round_to_bf16(gate[col] * eh0[col]);
    x[idx] = ::strix::numeric::round_to_bf16(x[idx] + term);
}

// Combines base logits of candidate IDs with scaled BF16-rounded low-rank deltas (out_scores may alias raw_deltas):
//   out_scores[q] = base_logits_row[cand_ids[q]] + slot_scale * round_to_bf16(raw_deltas[q])
__global__ void logit_correction_combine_bf16_kernel(const float* __restrict__ base_logits_row,
                                                     const std::uint32_t* __restrict__ cand_ids,
                                                     const float* raw_deltas, float slot_scale,
                                                     std::uint32_t vocab, std::uint32_t cand,
                                                     float* out_scores) {
    const std::uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= cand) return;
    const std::uint32_t id = cand_ids[q];
    const float base = id < vocab ? base_logits_row[id] : __uint_as_float(0x7fc00000U);
    const float delta = ::strix::numeric::round_to_bf16(raw_deltas[q]);
    out_scores[q] = base + slot_scale * delta;
}

// Assembles [y, round_to_bf16(slot_scale * lc_lat)] of length hidden + lc_rank in one launch.
__global__ void concat_scaled_bf16_kernel(const float* __restrict__ y, const float* __restrict__ lc_lat,
                                          float slot_scale, std::uint32_t hidden, std::uint32_t lc_rank,
                                          float* __restrict__ out) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t total = hidden + lc_rank;
    if (i >= total) return;
    if (i < hidden) out[i] = y[i];
    else out[i] = ::strix::numeric::round_to_bf16(slot_scale * lc_lat[i - hidden]);
}

inline unsigned block_chain_blocks(std::size_t n) noexcept { return static_cast<unsigned>((n + 255U) / 256U); }

inline void launch_fuse_slots_bf16(float* x, const float* eh0, const float* gate0, const float* gate1,
                                   const float* gate2, std::uint32_t hidden, std::uint32_t slots, hipStream_t stream) {
    if (slots == 0U || hidden == 0U) return;
    const std::size_t total = std::size_t{slots} * hidden;
    hipLaunchKernelGGL(fuse_slots_bf16_kernel, dim3(block_chain_blocks(total)), dim3(256U), 0, stream,
                       x, eh0, gate0, gate1, gate2, hidden, slots);
}

inline void launch_logit_correction_combine_bf16(const float* base_logits_row, const std::uint32_t* cand_ids,
                                                 const float* raw_deltas, float slot_scale, std::uint32_t vocab,
                                                 std::uint32_t cand, float* out_scores, hipStream_t stream) {
    if (cand == 0U) return;
    hipLaunchKernelGGL(logit_correction_combine_bf16_kernel, dim3(block_chain_blocks(cand)), dim3(256U), 0, stream,
                       base_logits_row, cand_ids, raw_deltas, slot_scale, vocab, cand, out_scores);
}

inline void launch_concat_scaled_bf16(const float* y, const float* lc_lat, float slot_scale, std::uint32_t hidden,
                                      std::uint32_t lc_rank, float* out, hipStream_t stream) {
    const std::size_t total = std::size_t{hidden} + lc_rank;
    if (total == 0U) return;
    hipLaunchKernelGGL(concat_scaled_bf16_kernel, dim3(block_chain_blocks(total)), dim3(256U), 0, stream,
                       y, lc_lat, slot_scale, hidden, lc_rank, out);
}

// ---- Full-vocab fused logit correction + greedy argmax ---------------------------------------------------------------
// Evaluates argmax_{i < vocab}(base_logits_row[i] + slot_scale * round_to_bf16(dot(lc_out[i], lc_lat)))
// across the ENTIRE vocabulary without pre-LC top-K shortlist clipping. 16 lanes collaborate per vocab row
// (coalesced 64B cache-line reads on int4_g128 [128]=68B rows, 32B coalesced reads on Q8_0, stride-16 on BF16).
inline constexpr std::uint32_t kFullLogitCorrMaxBlocks = 256U;

enum class LogitCorrWeightFormat : std::uint8_t { bf16 = 0, q8_0 = 1, int4_g128 = 2 };

[[nodiscard]] inline std::size_t lc_out_row_bytes(LogitCorrWeightFormat format, std::uint32_t lc_rank) {
    if (format == LogitCorrWeightFormat::int4_g128) {
        if ((lc_rank % ::strix::weight::int4_g128::kGroupSize) != 0U)
            throw std::invalid_argument("block_chain_hip: int4_g128 lc_rank must be divisible by 128");
        return (std::size_t{lc_rank} / ::strix::weight::int4_g128::kGroupSize) *
               ::strix::weight::int4_g128::kRowBlockBytes;
    }
    if (format == LogitCorrWeightFormat::q8_0) {
        if ((lc_rank % 32U) != 0U)
            throw std::invalid_argument("block_chain_hip: q8_0 lc_rank must be divisible by 32");
        return (std::size_t{lc_rank} / 32U) * 34U;
    }
    return std::size_t{lc_rank} * 2U;
}

template <LogitCorrWeightFormat Fmt>
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_partials_kernel(
    const float* __restrict__ base_logits_row, const std::uint8_t* __restrict__ lc_out,
    const float* __restrict__ lc_lat, float slot_scale, std::uint32_t vocab, std::uint32_t lc_rank,
    ::strix::argmax::Partial* __restrict__ partials, std::uint32_t token_offset = 0U) {
    constexpr unsigned kThreads = 256U;
    constexpr unsigned kGroupLanes = 16U;
    constexpr unsigned kRowsPerBlock = kThreads / kGroupLanes;
    constexpr unsigned kMaxSharedLat = 512U;

    __shared__ float s_lat[kMaxSharedLat];
    __shared__ ::strix::argmax::Partial s_part[kRowsPerBlock];

    const bool use_shared_lat = lc_rank <= kMaxSharedLat;
    if (use_shared_lat) {
        for (std::uint32_t c = threadIdx.x; c < lc_rank; c += kThreads) s_lat[c] = lc_lat[c];
    }
    __syncthreads();
    const float* const lat = use_shared_lat ? s_lat : lc_lat;

    const unsigned group = static_cast<unsigned>(threadIdx.x) / kGroupLanes;
    const unsigned lane = static_cast<unsigned>(threadIdx.x) % kGroupLanes;
    const std::size_t row_stride = [&]() -> std::size_t {
        if constexpr (Fmt == LogitCorrWeightFormat::int4_g128)
            return (std::size_t{lc_rank} / ::strix::weight::int4_g128::kGroupSize) *
                   ::strix::weight::int4_g128::kRowBlockBytes;
        else if constexpr (Fmt == LogitCorrWeightFormat::q8_0)
            return (std::size_t{lc_rank} / 32U) * 34U;
        else
            return std::size_t{lc_rank} * 2U;
    }();

    ::strix::argmax::Partial best = ::strix::argmax::empty();
    const std::uint32_t grid_rows = gridDim.x * kRowsPerBlock;
    for (std::uint32_t row = blockIdx.x * kRowsPerBlock + group; row < vocab; row += grid_rows) {
        const std::uint8_t* const rptr = lc_out + std::size_t{row} * row_stride;
        float acc = 0.0F;
        if constexpr (Fmt == LogitCorrWeightFormat::int4_g128) {
            for (std::uint32_t g = 0U; g < lc_rank; g += ::strix::weight::int4_g128::kGroupSize) {
                const std::uint8_t* const blk =
                    rptr + std::size_t{g / ::strix::weight::int4_g128::kGroupSize} *
                               ::strix::weight::int4_g128::kRowBlockBytes;
                float scale = 0.0F;
                __builtin_memcpy(&scale, blk, sizeof(float));
                std::uint32_t word = 0U;
                __builtin_memcpy(&word, blk + 4U + std::size_t{lane} * 4U, sizeof(word));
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
                const std::uint8_t* const blk = rptr + std::size_t{g / 32U} * 34U;
                const std::uint16_t d_bits = ::strix::weight::int4_g128::read_u16_le(blk);
                const float d = ::strix::weight::ieee_half::decode(d_bits);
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
        acc = acc + __shfl_down(acc, 8U, 16);
        acc = acc + __shfl_down(acc, 4U, 16);
        acc = acc + __shfl_down(acc, 2U, 16);
        acc = acc + __shfl_down(acc, 1U, 16);
        if (lane == 0U) {
            const float delta = ::strix::numeric::round_to_bf16(acc);
            const float score = base_logits_row[row] + slot_scale * delta;
            best = ::strix::argmax::choose(best, ::strix::argmax::load(score, token_offset + row));
        }
    }

    if (lane == 0U) s_part[group] = best;
    __syncthreads();
    for (unsigned stride = kRowsPerBlock / 2U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            s_part[threadIdx.x] = ::strix::argmax::choose(s_part[threadIdx.x], s_part[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) partials[blockIdx.x] = s_part[0];
}

__global__ __launch_bounds__(256) void full_vocab_lc_argmax_finish_kernel(
    const ::strix::argmax::Partial* __restrict__ partials, std::uint32_t count,
    ::strix::HipGreedyRowsReply* __restrict__ out_reply) {
    __shared__ ::strix::argmax::Partial values[256];
    const unsigned lane = static_cast<unsigned>(threadIdx.x);
    const auto best =
        ::strix::argmax::block_argmax_partials<256>(values, lane, partials, count, ::strix::argmax::empty());
    if (lane == 0U) *out_reply = ::strix::HipGreedyRowsReply{best.token, ::strix::argmax::status(best)};
}

// Reduces block partials of a vocab shard [token_offset, token_offset + local_vocab) into the shared 8 B
// tp_join::FinitePick wire format so TP2 ranks exchange 8 B/slot and join bitwise identically to full-vocab argmax.
__global__ __launch_bounds__(256) void full_vocab_lc_argmax_finish_pick_kernel(
    const ::strix::argmax::Partial* __restrict__ partials, std::uint32_t count,
    float* __restrict__ out_pick2) {
    __shared__ ::strix::argmax::Partial values[256];
    const unsigned lane = static_cast<unsigned>(threadIdx.x);
    const auto best =
        ::strix::argmax::block_argmax_partials<256>(values, lane, partials, count, ::strix::argmax::empty());
    if (lane == 0U) {
        ::strix::core::tp_join::encode_finite_pick(
            ::strix::core::tp_join::FinitePick{best.value, best.token, best.bad, best.valid}, out_pick2);
    }
}

inline std::uint32_t launch_full_vocab_logit_correction_partials(
    const float* base_logits_row, const std::uint8_t* lc_out, LogitCorrWeightFormat format, const float* lc_lat,
    float slot_scale, std::uint32_t vocab, std::uint32_t token_offset, std::uint32_t lc_rank,
    ::strix::argmax::Partial* partials, hipStream_t stream) {
    if (vocab == 0U || lc_rank == 0U || !base_logits_row || !lc_out || !lc_lat || !partials)
        throw std::invalid_argument("block_chain_hip: invalid full-vocab logit correction arguments");
    (void)lc_out_row_bytes(format, lc_rank);
    const std::uint32_t needed = (vocab + 15U) / 16U;
    const std::uint32_t blocks = needed < kFullLogitCorrMaxBlocks ? needed : kFullLogitCorrMaxBlocks;
    switch (format) {
    case LogitCorrWeightFormat::int4_g128:
        hipLaunchKernelGGL(full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::int4_g128>, dim3(blocks),
                           dim3(256U), 0, stream, base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank,
                           partials, token_offset);
        break;
    case LogitCorrWeightFormat::q8_0:
        hipLaunchKernelGGL(full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::q8_0>, dim3(blocks),
                           dim3(256U), 0, stream, base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank,
                           partials, token_offset);
        break;
    case LogitCorrWeightFormat::bf16:
        hipLaunchKernelGGL(full_vocab_lc_argmax_partials_kernel<LogitCorrWeightFormat::bf16>, dim3(blocks),
                           dim3(256U), 0, stream, base_logits_row, lc_out, lc_lat, slot_scale, vocab, lc_rank,
                           partials, token_offset);
        break;
    }
    return blocks;
}

inline void launch_full_vocab_logit_correction_argmax(
    const float* base_logits_row, const std::uint8_t* lc_out, LogitCorrWeightFormat format, const float* lc_lat,
    float slot_scale, std::uint32_t vocab, std::uint32_t lc_rank, ::strix::argmax::Partial* partials,
    ::strix::HipGreedyRowsReply* out_reply, hipStream_t stream) {
    if (!out_reply) throw std::invalid_argument("block_chain_hip: null full-vocab logit correction reply");
    const std::uint32_t blocks = launch_full_vocab_logit_correction_partials(
        base_logits_row, lc_out, format, lc_lat, slot_scale, vocab, 0U, lc_rank, partials, stream);
    hipLaunchKernelGGL(full_vocab_lc_argmax_finish_kernel, dim3(1U), dim3(256U), 0, stream, partials, blocks,
                       out_reply);
}

inline void launch_full_vocab_logit_correction_pick(
    const float* base_logits_row, const std::uint8_t* lc_out, LogitCorrWeightFormat format, const float* lc_lat,
    float slot_scale, std::uint32_t local_vocab, std::uint32_t token_offset, std::uint32_t lc_rank,
    ::strix::argmax::Partial* partials, float* out_pick2, hipStream_t stream) {
    if (!out_pick2) throw std::invalid_argument("block_chain_hip: null sharded logit correction pick output");
    const std::uint32_t blocks = launch_full_vocab_logit_correction_partials(
        base_logits_row, lc_out, format, lc_lat, slot_scale, local_vocab, token_offset, lc_rank, partials, stream);
    hipLaunchKernelGGL(full_vocab_lc_argmax_finish_pick_kernel, dim3(1U), dim3(256U), 0, stream, partials, blocks,
                       out_pick2);
}

}  // namespace strix::spec::block_chain
