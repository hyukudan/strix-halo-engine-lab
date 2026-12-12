#include "cuda/core/rot_lut325_cuda.cuh"
#include "strix/cuda/core/rot_lut325.hpp"

namespace strix::cuda::core::rot_lut325 {

struct Runtime {
    using Grid = dim3;
    using Error = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr Error invalid = cudaErrorInvalidValue, success = cudaSuccess;
    static Error last_error() { return cudaGetLastError(); }
};

cudaError_t launch(const strix::core::rot_lut325::Launch& args, cudaStream_t stream) {
    return strix::core::rot_lut325::device::launch<Warp32, Runtime>(args, stream);
}

}  // namespace strix::cuda::core::rot_lut325
