#pragma once

#include <hip/hip_runtime_api.h>
#include "strix/core/rot_lut325_launch.hpp"

namespace strix::hip_rot_lut325 {
// Asynchronous wave32 launch. A bad device expert index yields NaN in
// that slot without reading outside the bank.
[[nodiscard]] hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream);
}  // namespace strix::hip_rot_lut325
