#pragma once

#include "core/f16_tile_gemm_panel.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>

namespace strix::core::f16_tile_gemm::panel {

template <bool Accumulate>
inline void launch(const _Float16* weights, const _Float16* x, unsigned rows, unsigned outputs, unsigned stride,
                   const float* scale, const float* bias, float* out, bool split, bool pipeline, hipStream_t stream) {
    const auto enqueue = [&]<bool Split, bool Pipeline>() {
        constexpr unsigned cols = Split ? 128U : 256U;
        const dim3 grid((outputs + cols - 1) / cols, (rows + 127U) / 128U);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_kernel<Accumulate, Split, Pipeline>), grid, dim3(256), 0, stream,
                            weights, x, rows, outputs, stride, scale, bias, out);
    };
    if (pipeline) {
        if (split) enqueue.template operator()<true, true>();
        else enqueue.template operator()<false, true>();
    } else {
        if (split) enqueue.template operator()<true, false>();
        else enqueue.template operator()<false, false>();
    }
}

}  // namespace strix::core::f16_tile_gemm::panel
