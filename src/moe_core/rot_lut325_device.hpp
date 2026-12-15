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

// The same fold over pairs that an expert-major walk wrote out of slot
// order. inverse[r * top_k + k] names the pair of slot k of row r. When
// shared is non-null, adds shared[r * width + n] after the FMA fold.
template <class Ops>
__global__ void combine_pairs(const float* pairs, const float* coefficients, const unsigned* inverse, float* output,
                              unsigned top_k, unsigned width, const float* shared = nullptr) {
    const unsigned n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= width) return;
    const unsigned first = blockIdx.y * top_k;
    float sum = 0;
    for (unsigned j = first; j < first + top_k; ++j)
        sum = fmaf(coefficients[j], pairs[std::size_t{inverse ? inverse[j] : j} * width + n], sum);
    const std::size_t at = std::size_t{blockIdx.y} * width + n;
    output[at] = shared ? sum + shared[at] : sum;
}

// Scatter expert-major pair outputs back to their original assignment slot indices (slots[p] = r * top_k + k),
// for active pairs p < begins[*group_count] (when group_count/begins are set, else all max_pairs).
template <class Ops>
__global__ void scatter_pairs(const float* pairs, const unsigned* slots, const unsigned* group_count,
                              const unsigned* begins, float* output, unsigned max_pairs, unsigned width) {
    const unsigned p = blockIdx.y;
    const unsigned active = (group_count && begins) ? begins[*group_count] : max_pairs;
    if (p >= active || p >= max_pairs) return;
    const unsigned n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= width) return;
    const unsigned slot = slots[p];
    output[std::size_t{slot} * width + n] = pairs[std::size_t{p} * width + n];
}

}  // namespace strix::moe_core::rot_lut325
