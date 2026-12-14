#include "cuda/core/rot_lut325_cuda.cuh"
#include "strix/cuda/core/rot_lut325.hpp"

namespace strix::cuda::core::rot_lut325 {

cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream) {
    return strix::core::rot_lut325::device::launch<Warp32, Runtime>(args, stream);
}

namespace {
namespace device = strix::core::rot_lut325::device;
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return strix::core::rot_lut325::swiglu(gate, up); }
};
}  // namespace

cudaError_t stage_a8(const strix::core::rot_lut325::StageA8Launch& args, cudaStream_t stream) {
    return device::launch_stage_a8<Warp32, Runtime>(args, stream);
}
cudaError_t project_a8(const strix::core::rot_lut325::WalkA8Launch& args, cudaStream_t stream) {
    return device::launch_walk_a8<Warp32, Runtime, device::Plain>(args, stream);
}
cudaError_t swiglu_a8(const strix::core::rot_lut325::WalkA8Launch& args, cudaStream_t stream) {
    return device::launch_walk_a8<Warp32, Runtime, device::Gated<Swiglu>>(args, stream);
}
cudaError_t combine_pairs(const strix::core::rot_lut325::CombineLaunch& args, cudaStream_t stream) {
    return device::launch_combine_pairs<Warp32, Runtime>(args, stream);
}

}  // namespace strix::cuda::core::rot_lut325
