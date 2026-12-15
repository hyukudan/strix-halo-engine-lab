#include "cuda/core/rot_lut325_cuda.cuh"
#include "strix/cuda/core/rot_lut325.hpp"
#include "strix/moe/declared_exp.hpp"

namespace strix::cuda::core::rot_lut325 {

cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream) {
    return strix::core::rot_lut325::device::launch<Warp32, Runtime>(args, stream);
}

namespace {
namespace device = strix::core::rot_lut325::device;
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return strix::core::rot_lut325::swiglu(gate, up); }
};
// The clamped SwiGLU of a family that declares one (strix/moe/declared_exp.hpp), at the limit of the launch header.
struct SwigluClamped {
    __device__ static __forceinline__ float apply(float gate, float up) {
        return strix::moe::declared_math::swiglu_clamped(gate, up, strix::core::rot_lut325::kSwigluClampLimit);
    }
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
cudaError_t swiglu_clamped_a8(const strix::core::rot_lut325::WalkA8Launch& args, float limit, cudaStream_t stream) {
    if (!(limit == strix::core::rot_lut325::kSwigluClampLimit)) return cudaErrorInvalidValue;
    return device::launch_walk_a8<Warp32, Runtime, device::Gated<SwigluClamped>>(args, stream);
}
cudaError_t combine_pairs(const strix::core::rot_lut325::CombineLaunch& args, cudaStream_t stream) {
    return device::launch_combine_pairs<Warp32, Runtime>(args, stream);
}
cudaError_t scatter_pairs(const strix::core::rot_lut325::ScatterPairsLaunch& args, cudaStream_t stream) {
    return device::launch_scatter_pairs<Warp32, Runtime>(args, stream);
}

}  // namespace strix::cuda::core::rot_lut325
