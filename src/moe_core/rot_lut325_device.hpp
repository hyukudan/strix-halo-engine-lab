#pragma once

// RotLUT-3.25 projection epilogue for either backend. The gather maps
// (input, slot) to an expert before the weight walk. Keep the final fold
// independent of scheduling and free of cross-block atomics.
namespace strix::moe_core::rot_lut325 {

template <class Ops>
__global__ void combine(const float* slots, const float* coefficients, float* output,
                        unsigned top_k, unsigned width) {
    const unsigned n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= width) return;
    const unsigned first = blockIdx.y * top_k;
    float sum = 0;
    for (unsigned j = first; j < first + top_k; ++j)
        sum = fmaf(coefficients[j], slots[std::size_t{j} * width + n], sum);
    output[std::size_t{blockIdx.y} * width + n] = sum;
}

}  // namespace strix::moe_core::rot_lut325
