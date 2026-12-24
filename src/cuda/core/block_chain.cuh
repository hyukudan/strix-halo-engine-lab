#pragma once
// Shared CUDA device primitives for parallel block-drafter (DFly2) fusion, low-rank logit correction scoring,
// and scaled confidence input assembly. Direct CUDA counterpart to src/spec/block/block_chain_hip.hpp.
// Matches host reference bit-for-bit (0 ULP) using strix::numeric::round_to_bf16.
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::block_chain {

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

}  // namespace strix::cuda::core::block_chain
