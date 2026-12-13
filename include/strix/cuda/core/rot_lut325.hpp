#pragma once

#include <cuda_runtime_api.h>
#include "strix/core/rot_lut325_launch.hpp"

namespace strix::cuda::core::rot_lut325 {
// Asynchronous warp32 launch, same device argument contract as HIP.
[[nodiscard]] cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream);
}  // namespace strix::cuda::core::rot_lut325
