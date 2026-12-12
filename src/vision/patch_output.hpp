#pragma once
// Inverse of a temporal RGB patch projection. Each block contains time-major
// patches followed by suffix rows. Drop its leading frames, including in the
// last partial block. The projection is [row][channel][time][y][x].
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__)
#define STRIX_PATCH_HD __host__ __device__
#else
#define STRIX_PATCH_HD
#endif

namespace strix::vision {

template<unsigned Patch, unsigned Depth, unsigned Block, unsigned Drop>
struct PatchOutput {
    static_assert(Patch && Depth && Block && Drop < Depth);  // even a one-step tail contributes
    static constexpr unsigned kept = Depth * Block - Drop;
    unsigned ny, nx, suffix, frames;
    float scale[3], offset[3];

    STRIX_PATCH_HD std::size_t plane() const { return std::size_t(ny) * nx * Patch * Patch; }
    STRIX_PATCH_HD std::size_t source(unsigned frame, unsigned y, unsigned x) const {
        const unsigned block = frame / kept, local = frame % kept + Drop;
        const unsigned t = block * Block + local / Depth;
        const std::size_t row = (std::size_t(t) * ny + y / Patch) * nx + x / Patch + std::size_t(block) * suffix;
        return ((row * (3 * Depth) + local % Depth) * Patch + y % Patch) * Patch + x % Patch;
    }
    STRIX_PATCH_HD float normalize(float x, unsigned channel) const {
#if defined(__HIP_DEVICE_COMPILE__)
        const float u = __fadd_rn(__fmul_rn(x, scale[channel]), offset[channel]);
#else
        const float u = x * scale[channel] + offset[channel];  // contraction off
#endif
        return u < 0.0F ? 0.0F : (u > 1.0F ? 1.0F : u);
    }
};

#if defined(__HIPCC__)
// Four adjacent pixels per lane. No temporary unpacked image. Planar FP32 is
// the reference interface, packed RGB24 is truncated after the same clamp.
template<class Out, unsigned Patch, unsigned Depth, unsigned Block, unsigned Drop>
__global__ __launch_bounds__(256) void patch_output_kernel(
        const _Float16* __restrict__ rows, PatchOutput<Patch, Depth, Block, Drop> layout, Out* __restrict__ dst) {
    static_assert(Patch % 4 == 0 && (std::is_same_v<Out, float> || std::is_same_v<Out, std::uint8_t>));
    const unsigned f = blockIdx.y, width = layout.nx * Patch;
    const unsigned i = (blockIdx.x * 256U + threadIdx.x) * 4U;
    const std::size_t plane = layout.plane();
    if (i >= plane) return;
    const std::size_t src = layout.source(f, i / width, i % width);
    const std::size_t pos = f * plane + i;
    std::uint8_t rgb[12];
#pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        _Float16 h[4];
        __builtin_memcpy(h, rows + src + c * Depth * Patch * Patch, sizeof(h));
        float out[4];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float u = layout.normalize(static_cast<float>(h[j]), c);
            if constexpr (std::is_same_v<Out, float>) out[j] = u;
            else rgb[3 * j + c] = static_cast<std::uint8_t>(u * 255.0F);
        }
        if constexpr (std::is_same_v<Out, float>)
            __builtin_memcpy(dst + c * layout.frames * plane + pos, out, sizeof(out));
    }
    if constexpr (!std::is_same_v<Out, float>) __builtin_memcpy(dst + pos * 3, rgb, sizeof(rgb));
}
#endif

}  // namespace strix::vision

#undef STRIX_PATCH_HD
