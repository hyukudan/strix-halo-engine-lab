#pragma once

// Device helpers of the deepseek41 CUDA kernels: the declared reductions of ds41-exact-v1 (ds41_layer.hpp) and the A8
// group quantizer, written so that the FP32 operations run in the reference order (the translation units are built
// without contraction).

#include "../../core/dense/a8_helpers.cuh"
#include "../../core/dense/lane_dot.cuh"
#include "strix/cuda/ds41_common.hpp"
#include "strix/ds41_layer.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::ds41::cuda::detail {

inline constexpr std::uint32_t chunk = ::strix::core::dot_chunk;

using ::strix::cuda::core::dense::detail::a8_group;
using ::strix::cuda::core::dense::detail::full_mask;
using ::strix::cuda::core::dense::detail::require;

// The butterfly v[l] = v[l] + v[l ^ d], d = 16 .. 1 (every lane ends with lane 0's value).
using ::strix::cuda::core::butterfly;
using ::strix::cuda::core::lane_dot;

// A8 of the n values y[0..n) (n a multiple of 32) by one block: warp w takes groups w, w + warps, ...
__device__ __forceinline__ void a8_row(const float* y, std::uint32_t n, std::int8_t* codes, float* deltas, std::int32_t* sums) {
    const std::uint32_t lane = threadIdx.x & 31U, warps = blockDim.x / 32U;
    for (std::uint32_t g = threadIdx.x / 32U; g < n / 32U; g += warps) {
        float delta;
        std::int32_t sum;
        const auto code = a8_group(y[32U * g + lane], delta, sum);
        codes[32U * g + lane] = static_cast<std::int8_t>(code);
        if (lane == 0) { deltas[g] = delta; sums[g] = sum; }
    }
}

}  // namespace strix::ds41::cuda::detail
