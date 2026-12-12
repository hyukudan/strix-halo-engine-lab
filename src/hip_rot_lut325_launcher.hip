#include <hip/hip_runtime.h>

#include "core/hip_rot_lut325_kernels.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

namespace strix::hip_rot_lut325 {

struct Runtime {
    using Grid = dim3;
    using Error = hipError_t;
    using Stream = hipStream_t;
    static constexpr Error invalid = hipErrorInvalidValue, success = hipSuccess;
    static Error last_error() { return hipGetLastError(); }
};

hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream) {
    return core::rot_lut325::device::launch<Wave32, Runtime>(args, stream);
}

}  // namespace strix::hip_rot_lut325
