#pragma once

// Per-head RMS normalization of a recurrent readout followed by a sigmoid output gate.
#if defined(__HIPCC__) || defined(__CUDACC__)
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "core/ordered_reduce.hpp"
#else
#include <cuda_runtime.h>
#endif
#include "ops/norm/row_reduction.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/declared.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::attn_core {

template <class Policy, bool WaveTree = false>
static __global__ __launch_bounds__(Policy::width) void recurrent_gated_rms_kernel(
    unsigned heads, const std::uint16_t* weight, const float* input, const float* gate, float* output) {
    constexpr unsigned width = Policy::width;
    __shared__ float scratch[width];
    const unsigned h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const std::size_t at = (static_cast<std::size_t>(r) * heads + h) * width + lane;
    const float value = input[at];
    const float square = __builtin_fmaf(value, value, 0.0F);
    float sum;
#if defined(__HIPCC__)
    if constexpr (WaveTree)
        sum = core::ordered_reduce::tree_broadcast<width>(scratch, square, lane);
    else
#endif
        sum = ops::norm::lds_halving_sum<width>(scratch, square);
    const float rr = numeric::declared_rsqrt(sum / static_cast<float>(width) + Policy::epsilon);
    output[at] = ((value * rr) * numeric::bf16_bits::bf16_to_float(weight[lane])) * numeric::declared_sigmoid(gate[at]);
}

}  // namespace strix::attn_core
#endif
