#pragma once

// One logical wave per output. The transpose form reads a tied projection
// in reverse without staging a second copy of the matrix.
namespace strix::spec {
template<bool Transpose = false, bool Residual = false>
static __global__ void draft_project(const float* x, const float* weights, float* y,
                                     unsigned in, unsigned out) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= out) return;
    const unsigned lane = threadIdx.x % 32;
    x += size_t(blockIdx.y) * in;
    float value = 0;
    for (unsigned i = lane; i < in; i += 32) {
        const size_t j = Transpose ? size_t(i) * out + row : size_t(row) * in + i;
        value = fmaf(x[i], weights[j], value);
    }
    for (int delta = 16; delta; delta >>= 1) {
#ifdef __HIPCC__
        value += __shfl_down(value, unsigned(delta), 32);
#else
        value += __shfl_down_sync(0xffffffff, value, delta, 32);
#endif
    }
    if (!lane) {
        auto& dst = y[size_t(blockIdx.y) * out + row];
        if constexpr (Residual) dst += value;
        else dst = value;
    }
}
} // namespace strix::spec
