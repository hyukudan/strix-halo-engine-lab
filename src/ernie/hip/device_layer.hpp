#pragma once
// ERNIE 5.5 Flash Preview device layer interface (model adapter). The rank executable (apps/ernie_rank_main.hip) runs
// each decoder layer as: attention site mHC (shared core/hc_core + ops/norm) -> AttentionLayer::rows -> expansion ->
// FFN site mHC -> FfnLayer::rows -> expansion. The two branch classes below are header-only and bind shared families
// only (no ERNIE kernel bodies); the arithmetic contract of each is the host engine call it replaces:
//
//   AttentionLayer  (src/ernie/hip/attention_device.hpp)  == ernie::attention_reference (src/ernie/attention.cpp)
//       for the checkpoint contract set of the host chats (variants router-summed-scores, norm-routed-output,
//       kv-no-head-norm, vha-swap, checkpoint-attention, checkpoint-hc, checkpoint-stores), applied row by row in
//       position order. HCA layers (all but 7/14/21/28/35/42) and MLA layers. Positions < 2048 + 128 and < 128 of the
//       window are the first-token scope (dense: no R128 group closes, the indexer selects everything); the class
//       rejects (returns hipErrorNotSupported) a position past its supported range instead of computing wrong bits.
//   FfnLayer        (src/ernie/hip/ffn_device.hpp)        == the FFN branch of the host block (src/ernie/engine.cpp
//       feed_forward): dense SiTU FFN on layer 0, routed MoE (two sigmoid planes, bias-ranked top-10, divisor
//       max(sum, 1e-20), gain after, MXFP4 experts on the latent, latent RMS after the combine, fc2, shared expert).
//
// Common conventions:
//   - Weights& (device_weights.hpp) uploads a tensor on first use; constructors may pre-upload their layer.
//   - x: FP32 rows [rows][4096] = the branch input the host passes (the normed collapse, BF16-valued).
//   - out: FP32 rows [rows][4096] = exactly what the host branch returns for those rows (same stores / rounding).
//   - rows >= 1, positions [position, position + rows) consecutive; the attention appends them to its own cache.
//   - Everything is enqueued on `stream`; a member may synchronise the stream (first-token scope) but must leave no
//     work pending on any other stream when it returns.
//   - Errors: a hipError_t; never exit / abort.
//
//   class AttentionLayer {
//   public:
//       AttentionLayer(device::Weights& w, unsigned layer, unsigned max_positions);
//       hipError_t rows(const float* x, unsigned rows, unsigned position, float* out, hipStream_t stream);
//       std::size_t device_bytes() const;   // cache + scratch
//   };
//   class FfnLayer {
//   public:
//       FfnLayer(device::Weights& w, unsigned layer, FfnScratch& scratch);
//       hipError_t rows(const float* x, unsigned rows, float* out, hipStream_t stream);
//       std::size_t device_bytes() const;   // scratch
//   };
#include "ernie/hip/device_weights.hpp"
