#include "cuda/core/rot_lut325_cuda.cuh"
#include "strix/cuda/core/rot_lut325.hpp"

namespace strix::cuda::core::rot_lut325 {

cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream) {
    return strix::core::rot_lut325::device::launch<Warp32>(args, stream);
}

}  // namespace strix::cuda::core::rot_lut325
