#pragma once

#include <hip/hip_runtime_api.h>
#include "strix/core/rot_lut225_launch.hpp"

namespace strix::hip_rot_lut225 {
// rot-lut225 on the shared pair walks: asynchronous wave32 launches with the contracts of
// strix/hip_rot_lut325_launcher.hpp. The input stage and the ordered combine do not depend on the format:
// hip_rot_lut325::stage_a8 and hip_rot_lut325::combine_pairs serve all pair formats.
[[nodiscard]] hipError_t launch(const core::rot_lut225::Launch& args, hipStream_t stream);
// Integer evaluation (core::rot_lut225::kIntegerIdentity).
[[nodiscard]] hipError_t project_a8(const core::rot_lut225::WalkA8Launch& args, hipStream_t stream);
[[nodiscard]] hipError_t swiglu_a8(const core::rot_lut225::WalkA8Launch& args, hipStream_t stream);
[[nodiscard]] hipError_t swiglu_clamped_a8(const core::rot_lut225::WalkA8Launch& args, float limit, hipStream_t stream);
}  // namespace strix::hip_rot_lut225
