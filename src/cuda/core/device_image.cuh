#pragma once

#include <cuda_runtime.h>

namespace strix::cuda::core {

// Query the image in the current device context without launching a kernel.
cudaError_t compiled_image_version(int& version);

}  // namespace strix::cuda::core
