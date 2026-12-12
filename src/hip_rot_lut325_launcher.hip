#include "core/hip_rot_lut325_kernels.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

namespace strix::hip_rot_lut325 {

hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream) {
    return core::rot_lut325::device::launch<Wave32>(args, stream);
}

}  // namespace strix::hip_rot_lut325
