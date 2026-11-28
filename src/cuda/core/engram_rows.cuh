#pragma once

#include "strix/engram/inject.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::engram::cuda {

inline constexpr std::uint32_t folded_max_chunks = 32;

// One vector per ID, with E4M3 codes and one E8M0 scale per 32 values.
cudaError_t gather_e4m3_e8m0_256(const std::uint8_t* table, const std::uint64_t* ids, std::uint32_t count,
                                std::uint8_t* out, cudaStream_t stream);
cudaError_t decode_e4m3_e8m0_256_bf16(const std::uint8_t* rows, std::uint32_t count, std::size_t values, float* out,
                                     cudaStream_t stream);

// Folded injection with four residual copies and an unmasked row. Each block owns one copy.
cudaError_t inject_folded_four(const InjectView& view, cudaStream_t stream);

}  // namespace strix::engram::cuda
