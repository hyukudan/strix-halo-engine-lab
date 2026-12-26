#pragma once
// Shared CUDA device primitives for parallel block-drafter (DFly2) fusion, low-rank logit correction scoring,
// and scaled confidence input assembly. Direct CUDA counterpart to src/spec/block/block_chain_hip.hpp.
// Matches host reference bit-for-bit (0 ULP) using strix::numeric::round_to_bf16.
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include "strix/head_argmax.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::block_chain {

inline constexpr std::uint32_t kFullLogitCorrMaxBlocks = 564U;  // 3 x 188 SMs on RTX PRO 6000 Blackwell (full waves)

enum class LogitCorrWeightFormat : std::uint8_t { bf16 = 0, q8_0 = 1, int4_g128 = 2 };

// Fuses slots 0..slots-1 (slots <= 3) in one launch:
//   x[slot * hidden + col] = round_to_bf16(x[slot * hidden + col] + round_to_bf16(gate[slot][col] * eh0[col]))
cudaError_t enqueue_fuse_slots_bf16(float* x, const float* eh0, const float* gate0, const float* gate1,
                                    const float* gate2, std::uint32_t hidden, std::uint32_t slots,
                                    cudaStream_t stream = nullptr);

// Combines base logits of candidate IDs with scaled BF16-rounded low-rank deltas (out_scores may alias raw_deltas):
//   out_scores[q] = base_logits_row[cand_ids[q]] + slot_scale * round_to_bf16(raw_deltas[q])
cudaError_t enqueue_logit_correction_combine_bf16(const float* base_logits_row, const std::uint32_t* cand_ids,
                                                  const float* raw_deltas, float slot_scale, std::uint32_t vocab,
                                                  std::uint32_t cand, float* out_scores,
                                                  cudaStream_t stream = nullptr);

// Assembles [y, round_to_bf16(slot_scale * lc_lat)] of length hidden + lc_rank in one launch.
cudaError_t enqueue_concat_scaled_bf16(const float* y, const float* lc_lat, float slot_scale,
                                       std::uint32_t hidden, std::uint32_t lc_rank, float* out,
                                       cudaStream_t stream = nullptr);

// Full-vocab fused logit correction + greedy argmax (exact CUDA counterpart to block_chain_hip.hpp):
//   argmax_{i < vocab} (base_logits_row[i] + slot_scale * round_to_bf16(dot(lc_out[i], lc_lat)))
// Supports int4_g128 (68 B/group, lc_rank % 128 == 0), q8_0 (34 B/block, lc_rank % 32 == 0), and bf16.
// Writes winning token ID to `*out_token` (suitable as device input to embedding_rows for the next slot)
// and sets `*out_status` (optional) to 0 if all scores were finite, or 1 if any non-finite / empty score occurred.
// `partials` must hold at least `kFullLogitCorrMaxBlocks` elements of `strix::head_argmax::Pick`.
cudaError_t enqueue_full_vocab_lc_argmax(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         ::strix::head_argmax::Pick* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_status = nullptr, cudaStream_t stream = nullptr);

// Same corrected scores as argmax. Disjoint row partitions keep the two IDs distinct.
struct LcTop2Partial : ::strix::head_argmax::Pick {
    float second_value = 0.0F;
    std::uint32_t second_index = ::strix::head_argmax::kNone;
};

// One slot, vocab >= 2. Supply kFullLogitCorrMaxBlocks partials. Lower IDs win ties.
// On success gap = winning score minus runner-up score. On bad scores both IDs and gap
// are zero and optional status is 1. Outputs and scratch must be disjoint.
cudaError_t enqueue_full_vocab_lc_top2(const float* base_logits_row, const std::uint8_t* lc_out,
                                         LogitCorrWeightFormat format, const float* lc_lat, float slot_scale,
                                         std::uint32_t vocab, std::uint32_t lc_rank,
                                         LcTop2Partial* partials, std::uint32_t* out_token,
                                         std::uint32_t* out_second, float* out_gap,
                                         std::uint32_t* out_status = nullptr, cudaStream_t stream = nullptr);

// One autoregressive slot. ids[k], 1 <= k <= 64, weight[vocab,hidden] (BF16 bits),
// y[hidden] (FP32), both 16-byte aligned, hidden divisible by 8. Supply 8 Pick partials.
// DenseArith::fp32 base + slot_scale * FP32 LC dot (no BF16 delta rounding).
// LC layouts as above (BF16 needs 2-byte alignment). Invalid IDs or nonfinite scores
// return token zero and set optional status to 1. Only the supplied shortlist competes.
cudaError_t enqueue_rescore_top64_lc(
    const std::uint32_t* ids, const std::uint16_t* weight, const float* y,
    const std::uint8_t* lc_out, LogitCorrWeightFormat format, const float* lc_lat,
    float slot_scale, std::uint32_t vocab, std::uint32_t hidden, std::uint32_t lc_rank,
    std::uint32_t k, ::strix::head_argmax::Pick* partials, std::uint32_t* out_token,
    std::uint32_t* out_status = nullptr, cudaStream_t stream = nullptr);

}  // namespace strix::cuda::core::block_chain
