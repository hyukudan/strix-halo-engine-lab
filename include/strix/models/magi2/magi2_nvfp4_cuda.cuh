#pragma once

#include "magi2_geometry.hpp"
#include <cuda_runtime.h>

namespace strix::magi2 {
// One staged slot per selected expert, with the two resident scales gathered
// separately in slot order. The probe uses gate rows followed by up rows.
struct Nvfp4Slot {
    static constexpr int hidden = 512, inter = 2048;
    static_assert(2 * hidden * inter == gate_elements && hidden * inter == down_elements);
    const unsigned char* slots;
    const float2* secondary;
    static constexpr auto gate_scale = slot_offsets[1], down_code = slot_offsets[2], down_scale = slot_offsets[3];

    template<bool Gate>
    __device__ auto plane(unsigned expert) const {
        constexpr auto code = Gate ? 0 : down_code;
        constexpr auto scale = Gate ? gate_scale : down_scale;
        const auto* base = slots + expert * slot_bytes;
        const auto s = secondary[expert];
        struct Plane {
            const unsigned char *codes, *scales;
            float secondary;
        };
        return Plane{base + code, base + scale, Gate ? s.x : s.y};
    }
};
} // namespace strix::magi2
