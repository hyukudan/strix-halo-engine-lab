#pragma once

#include <strix/moe/w2_pair_block.cuh>
#include <cstring>
#include <strix/weight/formats/scalar_float.hpp>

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

inline constexpr unsigned tile_rows = 128;
inline constexpr unsigned waves = 16;

inline bool aligned_tile(const std::uint8_t* codes, const std::uint8_t* exps, unsigned width) {
    return width % tile_rows == 0 &&
           ((reinterpret_cast<std::uintptr_t>(codes) | reinterpret_cast<std::uintptr_t>(exps)) & 3U) == 0;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_DEVICE __device__ __forceinline__
#else
#define STRIX_PAIR_DEVICE inline
#endif

STRIX_PAIR_DEVICE std::uint32_t load_four(const std::uint8_t* p) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return *reinterpret_cast<const std::uint32_t*>(p);
#else
    std::uint32_t word;
    std::memcpy(&word, p, sizeof(word));
    return word;
#endif
}

// Visit four lows before their highs, as in B17. Either scalar in a
// live pair may still be zero.
template<class Dot>
STRIX_PAIR_DEVICE void visit_four(const std::uint8_t* pair, unsigned width, unsigned nz, Dot& dot) {
    const unsigned pm = (nz | (nz >> 16)) & 0xffffU;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned g = 0; g < 16; g += 4) {
        std::uint32_t words[4];
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned i = 0; i < 4; ++i)
            words[i] = (pm & (1U << (g+i))) ? load_four(pair + (g+i)*width) : 0U;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned t = g + i%4 + (i/4)*16;
            if (nz & (1U << t)) dot.add(t, words[i%4] >> (4*(i/4)));
        }
    }
}
#undef STRIX_PAIR_DEVICE
#undef STRIX_PAIR_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
static __global__ void pack_planes(const std::uint8_t* src, std::uint8_t* planes,
                                   std::size_t count, unsigned blocks, unsigned width) {
    const auto idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) pack_block(src, planes, count, blocks, width, idx);
}

// Transpose partials back to the incumbent lane order before its XOR butterfly.
__device__ __forceinline__ void store_four(float (&acc)[4], float* out) {
    __shared__ float partial[4][waves][33];
    const unsigned lane = threadIdx.x % waves;
    const unsigned row = threadIdx.x / waves;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        partial[i][threadIdx.x / 32][threadIdx.x % 32] = acc[i];
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        float v = partial[i][lane][row];
        for (unsigned offset = waves / 2; offset; offset >>= 1) {
#if defined(__HIPCC__)
            v += __shfl_xor(v, int(offset), waves);
#else
            v += __shfl_xor_sync(0xffffffffU, v, offset, waves);
#endif
        }
        if (!lane) out[row*4+i] = v;
    }
}

// HIP's two logical waves per physical wave retain independent b += 32
// sums. Their first XOR (offset 16) is local, leaving CUDA's 16-way tree.
template<class Dot, unsigned Groups>
__device__ __forceinline__ void routed_four(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids) {
    const unsigned slot = blockIdx.y;
    const unsigned tile = blockIdx.x * tile_rows;
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = tile + 4*lane;
    const unsigned blocks = mid / 32;
    const auto base = std::size_t(ids[slot]) * blocks;
    x += std::size_t(slot) * mid;
    float acc[4]{};
#pragma unroll 1
    for (unsigned group = 0; group < Groups; ++group) {
        float sum[4]{};
        for (unsigned b = threadIdx.x/32 + group*waves; b < blocks; b += Groups*waves) {
            const float xl = x[32*b + lane];
            const unsigned nz = Dot::vote(xl);
            if (!nz) continue;
            const auto scales = load_four(exps + (base+b)*width + row);
            Dot dot{xl};
            visit_four(codes + (base+b)*16*width + row, width, nz, dot);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                sum[i] += dot.result(i) * weight::scalar_float::e8m0(std::uint8_t(scales >> (8*i)));
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            acc[i] = group == 0 ? sum[i] : acc[i] + sum[i];
    }
    store_four(acc, y + std::size_t(slot)*width + tile);
}
#endif
} // namespace strix::moe::w2_pair_detail
