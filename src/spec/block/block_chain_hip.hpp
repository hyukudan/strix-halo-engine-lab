#pragma once

// Shared HIP device primitives for parallel block-drafter fusion, low-rank logit correction scoring, and
// scaled confidence input assembly (home: src/spec/block, shared across block-drafting families).
// Arithmetic matches the host reference (strix/spec/block/block_chain.hpp) using strix::numeric::round_to_bf16.
#include "strix/numeric/declared.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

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
                                                     const float* __restrict__ raw_deltas, float slot_scale,
                                                     std::uint32_t vocab, std::uint32_t cand,
                                                     float* __restrict__ out_scores) {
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

}  // namespace strix::spec::block_chain
