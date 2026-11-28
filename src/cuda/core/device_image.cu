#include "device_image.cuh"

namespace strix::cuda::core {
namespace {
__global__ void probe_kernel() {}
}  // namespace

cudaError_t compiled_image_version(int& version) {
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, probe_kernel);
    if (status == cudaSuccess) version = attr.binaryVersion;
    return status;
}

}  // namespace strix::cuda::core
