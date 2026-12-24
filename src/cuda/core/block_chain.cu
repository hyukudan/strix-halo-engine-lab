// Shared CUDA device primitives for parallel block-drafter (DFly2) fusion, low-rank logit correction scoring,
// and scaled confidence input assembly. Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false.

#include "block_chain.cuh"

#include "strix/numeric/declared.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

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

}  // namespace strix::cuda::core::block_chain
