#pragma once

#include "../reduce.cuh"

#include <cstdint>

namespace strix::cuda::core {

// Lane dot over n elements (lane l: elements l, l + 32, ... ascending, acc = acc + a * b from 0), then the butterfly.
template <class A, class B>
__device__ __forceinline__ float lane_dot(A a, B b, std::uint32_t n, std::uint32_t lane) {
    float acc = 0.0F;
    std::uint32_t i = lane;
    // steps of 8 class elements: the step's 16 loads are issued before its products (a loop that loads and adds one
    // element at a time pays a full load latency per element); the products are added in the same ascending order
    for (; i + 224U < n; i += 256U) {
        float av[8], bv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { av[k] = a(i + 32U * k); bv[k] = b(i + 32U * k); }
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = acc + av[k] * bv[k];
    }
    for (; i < n; i += 32U) acc = acc + a(i) * b(i);
    return butterfly(acc);
}

}  // namespace strix::cuda::core
