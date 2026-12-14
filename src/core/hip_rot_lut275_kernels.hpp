#pragma once

// rot-lut275 on the HIP Wave32 pair walks: the format's register tables on the shared ops
// (core/hip_rot_lut325_kernels.hpp).
#include "core/hip_rot_lut325_kernels.hpp"
#include "core/rot_lut275_device.hpp"

namespace strix::hip_rot_lut275 {
namespace rl = strix::core::rot_lut275;

struct Tables275 {
    using Format = rl::device::Pair275;
    static constexpr auto x = hip_rot_lut325::table(rl::kX), y = hip_rot_lut325::table(rl::kY);
    static constexpr auto x_levels = hip_rot_lut325::signed_table(rl::kX), y_levels = hip_rot_lut325::signed_table(rl::kY);
};
using Wave32 = hip_rot_lut325::Wave32Of<Tables275>;
using hip_rot_lut325::Runtime;

}  // namespace strix::hip_rot_lut275
