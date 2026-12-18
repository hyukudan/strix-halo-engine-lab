#pragma once

// rot-lut225 on the HIP Wave32 pair walks: the format's 8-entry register tables (single v_perm_b32 decode) on the
// shared ops (core/hip_rot_lut325_kernels.hpp).
#include "core/hip_rot_lut325_kernels.hpp"
#include "core/rot_lut225_device.hpp"

namespace strix::hip_rot_lut225 {
namespace rl = strix::core::rot_lut225;

struct Tables225 {
    using Format = rl::device::Pair225;
    static constexpr auto x = hip_rot_lut325::table8(rl::kX), y = hip_rot_lut325::table8(rl::kY);
    static constexpr auto x_levels = hip_rot_lut325::signed_table8(rl::kX), y_levels = hip_rot_lut325::signed_table8(rl::kY);
};
using Wave32 = hip_rot_lut325::Wave32Of<Tables225>;
using hip_rot_lut325::Runtime;

}  // namespace strix::hip_rot_lut225
