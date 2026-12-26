#pragma once

#include "strix/engram/inject.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::engram::cuda {

// All pointers address mapped host memory. The producer sets the target before
// replay and release-stores ready after writing the rows. UINT64_MAX aborts.
// Abort and timeout trap the graph so no consumer can read incomplete rows.
cudaError_t wait_engram(const std::uint64_t* ready, const std::uint64_t* target, cudaStream_t stream,
                        std::uint64_t timeout_ns = 30000000000ULL);

inline constexpr std::uint32_t folded_max_chunks = 32;

// One vector per ID, with E4M3 codes and one E8M0 scale per 32 values.
cudaError_t gather_e4m3_e8m0_256(const std::uint8_t* table, const std::uint64_t* ids, std::uint32_t count,
                                std::uint8_t* out, cudaStream_t stream);
cudaError_t decode_e4m3_e8m0_256_bf16(const std::uint8_t* rows, std::uint32_t count, std::size_t values, float* out,
                                     cudaStream_t stream, bool pdl = false);
// Direct indexed decode from a resident table into BF16-rounded FP32, omitting packed staging.
cudaError_t decode_indexed_e4m3_e8m0_256_bf16(const std::uint8_t* table, const std::uint64_t* ids, std::uint32_t count,
                                             float* out, cudaStream_t stream, bool pdl = false);

// Folded injection with four residual copies and an unmasked row. Each block owns one copy.
bool folded_pdl_supported();
cudaError_t inject_folded_four(const InjectView& view, cudaStream_t stream, bool pdl = false);

}  // namespace strix::engram::cuda
