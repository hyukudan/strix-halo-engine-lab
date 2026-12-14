#pragma once
#include "strix/core/hip_greedy_output.hpp"

namespace strix {
// Same reduction as enqueue_hip_greedy_rows_device. Retain the winning
// logit and sticky status in one device-visible record per input row.
void enqueue_hip_greedy_candidates(std::span<const ExecutionBufferAddress> logits, std::uint32_t vocabulary,
    ExecutionBufferAddress partials, HipGreedyRowsPartial* device_replies, void* stream);
// Candidate-only finish of a fused producer, up to 16 contiguous rows.
void enqueue_hip_greedy_candidates_finish(ExecutionBufferAddress partials, std::uint32_t rows,
    std::uint32_t vocabulary, HipGreedyRowsPartial* device_replies, void* stream);
} // namespace strix
