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
namespace {
__global__ void stage_compact(device::StageA8 s, const unsigned* count, const unsigned* begins, unsigned rows) {
    const unsigned live = min(rows, begins[*count]);
    for (unsigned row = blockIdx.y; row < live; row += gridDim.y)
        device::stage_a8_row<Warp32>(s, row);
}
}  // namespace

cudaError_t stage_compact_a8(const rl::StageA8Launch& a, const unsigned* count, const unsigned* begins,
                             cudaStream_t stream) {
    if (!a.valid() || !count || !begins) return cudaErrorInvalidValue;
    const unsigned groups = a.columns / rl::kGroup;
    const dim3 grid((groups + 3) / 4, a.rows < 256 ? a.rows : 256);
    stage_compact<<<grid, 128, 0, stream>>>({a.x.data(), a.codes.data(), a.steps.data(), groups}, count, begins, a.rows);
    return cudaGetLastError();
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
