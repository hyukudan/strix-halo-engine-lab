#pragma once

#include <strix/moe/w2_pair_block.cuh>

namespace strix::moe::w2_pair_detail {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_HD __host__ __device__ __forceinline__
#else
#define STRIX_PAIR_HD inline
#endif

// Flatten expert and K block together. Each pair spans all output rows.
STRIX_PAIR_HD void pack_block(const std::uint8_t* src, std::uint8_t* planes,
                               std::size_t count, unsigned blocks, unsigned width, std::size_t idx) {
    const auto row = idx % width;
    const auto b = idx / width;
    const auto* raw = src + ((b / blocks * width + row) * blocks + b % blocks) * 17;
    planes[count * 16 + idx] = raw[0];
    for (unsigned j = 0; j < 16; ++j)
        planes[(b * 16 + j) * width + row] = raw[1 + j];
}

STRIX_PAIR_HD void load_pairs(std::uint8_t* dst, const std::uint8_t* row,
                              unsigned width, unsigned mask) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned j = 0; j < 16; ++j)
        dst[j] = (mask & (1U << j)) ? row[j * width] : 0;
}
#undef STRIX_PAIR_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
static __global__ void pack_planes(const std::uint8_t* src, std::uint8_t* planes,
                                   std::size_t count, unsigned blocks, unsigned width) {
    const auto idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) pack_block(src, planes, count, blocks, width, idx);
}

// Transpose partials back to the incumbent lane order before its XOR butterfly.
template<unsigned Lanes>
__device__ __forceinline__ void store_partial(float acc, float* out) {
    __shared__ float partial[Lanes][33];
    partial[threadIdx.x / 32][threadIdx.x % 32] = acc;
    __syncthreads();
    const unsigned lane = threadIdx.x % Lanes;
    const unsigned row = threadIdx.x / Lanes;
    acc = partial[lane][row];
    for (unsigned offset = Lanes / 2; offset; offset >>= 1) {
#if defined(__HIPCC__)
        acc += __shfl_xor(acc, int(offset), Lanes);
#else
        acc += __shfl_xor_sync(0xffffffffU, acc, offset, Lanes);
#endif
    }
    if (!lane) out[row] = acc;
}
#endif
} // namespace strix::moe::w2_pair_detail
