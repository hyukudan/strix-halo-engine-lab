#include "cuda/core/rot_lut325_cuda.cuh"
#include "core/rot_lut275_device.hpp"
#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/moe/declared_exp.hpp"

namespace strix::cuda::core::rot_lut275 {

namespace {
namespace r275 = strix::core::rot_lut275;
namespace device = strix::core::rot_lut325::device;
// The format's register tables on the shared warp32 ops.
struct Tables275 {
    using Format = r275::device::Pair275;
    static constexpr auto x = rot_lut325::table(r275::kX), y = rot_lut325::table(r275::kY);
    static constexpr auto x_levels = rot_lut325::signed_table(r275::kX), y_levels = rot_lut325::signed_table(r275::kY);
};
using Warp32 = rot_lut325::Warp32Of<Tables275>;
using rot_lut325::Runtime;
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

cudaError_t launch(const r275::Launch& args, cudaStream_t stream) { return device::launch<Warp32, Runtime>(args, stream); }
cudaError_t project_a8(const r275::WalkA8Launch& args, cudaStream_t stream) {
    return device::launch_walk_a8<Warp32, Runtime, device::Plain>(args, stream);
}
cudaError_t swiglu_a8(const r275::WalkA8Launch& args, cudaStream_t stream) {
    return device::launch_walk_a8<Warp32, Runtime, device::Gated<Swiglu>>(args, stream);
}
cudaError_t swiglu_clamped_a8(const r275::WalkA8Launch& args, float limit, cudaStream_t stream) {
    if (!(limit == strix::core::rot_lut325::kSwigluClampLimit)) return cudaErrorInvalidValue;
    return device::launch_walk_a8<Warp32, Runtime, device::Gated<SwigluClamped>>(args, stream);
}

}  // namespace strix::cuda::core::rot_lut275
