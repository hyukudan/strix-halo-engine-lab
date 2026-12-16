#pragma once
#include "strix/token_sampling.hpp"
#include <cuda_runtime.h>

namespace strix {
namespace {
#include "../../core/token_sampling_patch.inl"
}
inline void patch_cuda_logits_row(float* row, unsigned vocabulary, cudaStream_t stream, const LogitPatch& patch) {
    if (!patch.size && patch.force == UINT32_MAX) return;
    patch_target_logits<<<1, 32, 0, stream>>>(row, vocabulary, patch);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace strix
