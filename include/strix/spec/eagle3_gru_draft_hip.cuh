#pragma once

#include "strix/hip_arch_caps.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Keep mixed-target builds compilable. Nano admits this launch schedule
// only after checking gfx1151 and the runtime wave size.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
static_assert(STRIX_HIP_TARGET_WAVE_SIZE == 32 && __AMDGCN_WAVEFRONT_SIZE == 32,
              "EAGLE-3 requires a wave32 image");
#pragma clang diagnostic pop
#endif

namespace strix::spec::eagle3_gru::detail {
using Stream = hipStream_t;

__device__ inline float sum(float v) {
    for (unsigned d = 16; d; d >>= 1) v += __shfl_down(v, d, 32);
    return v;
}
} // namespace strix::spec::eagle3_gru::detail

#include "strix/spec/eagle3_gru_kernels.cuh"
