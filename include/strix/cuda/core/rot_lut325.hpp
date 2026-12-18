#pragma once

#include <cuda_runtime_api.h>
#include "strix/core/rot_lut325_launch.hpp"

namespace strix::cuda::core::rot_lut325 {
// Asynchronous warp32 launch, same device argument contract as HIP.
[[nodiscard]] cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream);
// Integer evaluation (strix::core::rot_lut325::kIntegerIdentity): the same launches and bits as the HIP binding.
[[nodiscard]] cudaError_t stage_a8(const strix::core::rot_lut325::StageA8Launch& args, cudaStream_t stream);
// Only stage the compact prefix begins[*count] produced by one expert range.
[[nodiscard]] cudaError_t stage_compact_a8(const strix::core::rot_lut325::StageA8Launch& args,
                                           const unsigned* count, const unsigned* begins, cudaStream_t stream);
[[nodiscard]] cudaError_t project_a8(const strix::core::rot_lut325::WalkA8Launch& args, cudaStream_t stream);
[[nodiscard]] cudaError_t swiglu_a8(const strix::core::rot_lut325::WalkA8Launch& args, cudaStream_t stream);
// The same walk with the clamped activation moe::declared_math::swiglu_clamped(gate, up, limit). The kernels hold
// core::rot_lut325::kSwigluClampLimit; any other limit returns cudaErrorInvalidValue before a launch.
[[nodiscard]] cudaError_t swiglu_clamped_a8(const strix::core::rot_lut325::WalkA8Launch& args, float limit,
                                            cudaStream_t stream);
[[nodiscard]] cudaError_t combine_pairs(const strix::core::rot_lut325::CombineLaunch& args, cudaStream_t stream);
[[nodiscard]] cudaError_t scatter_pairs(const strix::core::rot_lut325::ScatterPairsLaunch& args, cudaStream_t stream);
}  // namespace strix::cuda::core::rot_lut325
