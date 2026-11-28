#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core {

// One warp per row. Bias selects the experts, the unbiased scores set their weights.
// Ties prefer lower IDs and NaN keys follow the ordered scan.
inline constexpr std::uint32_t ordered_route_experts_per_lane = 16;

cudaError_t launch_ordered_route_select(std::uint32_t rows, const float* scores, std::uint32_t experts,
                                       const float* bias, const float* bias_image, const std::uint8_t* image_rows,
                                       std::uint32_t top_k, float route_scale, std::uint32_t* ids, float* weights,
                                       cudaStream_t stream);

}  // namespace strix::cuda::core
