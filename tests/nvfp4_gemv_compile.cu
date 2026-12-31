// Compile only. Force generation of the launcher and device body.
#include "strix/core/nvfp4_gemv.cuh"

auto compile_nvfp4_gemv(strix::core::nvfp4::Matrix a, const float* x, float* y) {
    return strix::core::nvfp4::launch(a, x, y, nullptr);
}
