#pragma once

#include "strix/hip_arch_caps.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if !STRIX_HIP_ARCH_RDNA35 || STRIX_HIP_TARGET_WAVE_SIZE != 32 || !defined(__gfx1151__)
#error "EAGLE-3 HIP requires gfx1151 wave32"
#endif
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "EAGLE-3 requires a wave32 image");
#endif

namespace strix::spec::eagle3_gru::detail {
using Stream = hipStream_t;

__device__ inline float sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffULL, v, d, 32);
    return v;
}
} // namespace strix::spec::eagle3_gru::detail

#include "strix/spec/eagle3_gru_kernels.cuh"
