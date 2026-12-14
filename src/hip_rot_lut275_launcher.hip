#include <hip/hip_runtime.h>

#include "core/hip_rot_lut275_kernels.hpp"
#include "strix/hip_rot_lut275_launcher.hpp"

namespace strix::hip_rot_lut275 {

namespace {
namespace device = core::rot_lut325::device;
// SiLU(gate) * up with the declared exponential, the activation of the rot-lut325 launcher.
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return core::rot_lut325::swiglu(gate, up); }
};
}  // namespace

hipError_t launch(const core::rot_lut275::Launch& args, hipStream_t stream) {
    return device::launch<Wave32, Runtime>(args, stream);
}
hipError_t project_a8(const core::rot_lut275::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Plain>(args, stream);
}
hipError_t swiglu_a8(const core::rot_lut275::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<Swiglu>>(args, stream);
}

}  // namespace strix::hip_rot_lut275
