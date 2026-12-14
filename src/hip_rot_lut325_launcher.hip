#include <hip/hip_runtime.h>

#include "core/hip_rot_lut325_kernels.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

namespace strix::hip_rot_lut325 {

hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream) {
    return core::rot_lut325::device::launch<Wave32, Runtime>(args, stream);
}

namespace {
namespace device = core::rot_lut325::device;
// SiLU(gate) * up with the declared exponential: basic IEEE operations
// only, so the host statement gives the same bits.
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return core::rot_lut325::swiglu(gate, up); }
};
}  // namespace

hipError_t stage_a8(const core::rot_lut325::StageA8Launch& args, hipStream_t stream) {
    return device::launch_stage_a8<Wave32, Runtime>(args, stream);
}
hipError_t project_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Plain>(args, stream);
}
hipError_t swiglu_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<Swiglu>>(args, stream);
}
hipError_t combine_pairs(const core::rot_lut325::CombineLaunch& args, hipStream_t stream) {
    return device::launch_combine_pairs<Wave32, Runtime>(args, stream);
}

}  // namespace strix::hip_rot_lut325
