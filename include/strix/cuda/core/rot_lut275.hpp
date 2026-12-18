#pragma once

#include <cuda_runtime_api.h>
#include "strix/core/rot_lut275_launch.hpp"

namespace strix::cuda::core::rot_lut275 {
// rot-lut275 on the shared pair walks: asynchronous warp32 launches, same device argument contract and bits as HIP.
// The input stage and the ordered combine are strix::cuda::core::rot_lut325::stage_a8 and combine_pairs.
[[nodiscard]] cudaError_t launch(const strix::core::rot_lut275::Launch& args, cudaStream_t stream);
[[nodiscard]] cudaError_t project_a8(const strix::core::rot_lut275::WalkA8Launch& args, cudaStream_t stream);
[[nodiscard]] cudaError_t swiglu_a8(const strix::core::rot_lut275::WalkA8Launch& args, cudaStream_t stream);
[[nodiscard]] cudaError_t swiglu_clamped_a8(const strix::core::rot_lut275::WalkA8Launch& args, float limit,
                                            cudaStream_t stream);
}  // namespace strix::cuda::core::rot_lut275
