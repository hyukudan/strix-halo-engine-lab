#include <hip/hip_runtime.h>

#include "core/hip_rot_lut225_kernels.hpp"
#include "strix/hip_rot_lut225_launcher.hpp"
#include "strix/moe/declared_exp.hpp"

namespace strix::hip_rot_lut225 {

namespace {
namespace device = core::rot_lut325::device;
// SiLU(gate) * up with the declared exponential, the activation of the rot-lut325 launcher.
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return core::rot_lut325::swiglu(gate, up); }
};
// The clamped SwiGLU of a family that declares one (strix/moe/declared_exp.hpp), at the limit of the launch header.
struct SwigluClamped {
    __device__ static __forceinline__ float apply(float gate, float up) {
        return moe::declared_math::swiglu_clamped(gate, up, core::rot_lut325::kSwigluClampLimit);
    }
};
}  // namespace

hipError_t launch(const core::rot_lut225::Launch& args, hipStream_t stream) {
    return device::launch<Wave32, Runtime>(args, stream);
}
hipError_t project_a8(const core::rot_lut225::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Plain>(args, stream);
}
hipError_t swiglu_a8(const core::rot_lut225::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<Swiglu>>(args, stream);
}
hipError_t swiglu_clamped_a8(const core::rot_lut225::WalkA8Launch& args, float limit, hipStream_t stream) {
    if (!(limit == core::rot_lut325::kSwigluClampLimit)) return hipErrorInvalidValue;
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<SwigluClamped>>(args, stream);
}

}  // namespace strix::hip_rot_lut225
