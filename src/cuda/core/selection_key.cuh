#pragma once

#include "strix/head_argmax.hpp"
#include <cuda_runtime.h>

namespace strix::cuda_core {

// Ascending keys for index and router scores. Both signed zeros tie.
__device__ __forceinline__ std::uint32_t ordered(float score) {
    return head_argmax::order_key(__float_as_uint(score));
}

}  // namespace strix::cuda_core
