#pragma once

#include <cstddef>

namespace strix::core::row_copy {

template <class T>
__global__ void store_scalar_kernel(T* dst, T value) { *dst = value; }

// Copy three projection planes in one launch. The second and third planes share a size.
[[maybe_unused]] static __global__ void copy_three_planes_kernel(const float* a, const float* b, const float* c, float* da, float* db, float* dc,
                                          unsigned first_size, unsigned other_size) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
         i < first_size + 2U * other_size; i += gridDim.x * blockDim.x) {
        if (i < first_size) da[i] = a[i];
        else if (i < first_size + other_size) db[i - first_size] = b[i - first_size];
        else dc[i - first_size - other_size] = c[i - first_size - other_size];
    }
}

// Concatenate two equally wide rows: out[r] = [a[r] | b[r]].
[[maybe_unused]] static __global__ void concat_equal_rows_kernel(const float* a, const float* b, float* out, unsigned rows, unsigned width) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * width; i += gridDim.x * blockDim.x) {
        const unsigned r = i / width, c = i % width;
        out[std::size_t(r) * 2U * width + c] = a[i];
        out[std::size_t(r) * 2U * width + width + c] = b[i];
    }
}

}  // namespace strix::core::row_copy
