#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/rot_lut325_a8_device.hpp"
#include "core/rot_lut325_device.hpp"
#include "cuda/arch/capability.hpp"
#include "cuda/core/common.cuh"

#include <type_traits>
#include "cuda/core/rot_lut_imma.cuh"

namespace strix::cuda::core::rot_lut325 {
namespace rl = strix::core::rot_lut325;

struct Words { unsigned a, b, c, d; };
constexpr Words table(const std::array<std::int8_t, 16>& levels) {
    const auto word = [&](unsigned base) {
        unsigned value = 0;
        for (unsigned j = 0; j < 4; ++j)
            value |= static_cast<unsigned>(128 + levels[base + j]) << (8 * j);
        return value;
    };
    return {word(0), word(4), word(8), word(12)};
}
inline constexpr auto kXTable = table(rl::kX);
inline constexpr auto kYTable = table(rl::kY);
// The signed levels of the integer walk, sixteen bytes packed into four words for __byte_perm.
constexpr Words signed_table(const std::array<std::int8_t, 16>& levels) {
    const auto word = [&](unsigned base) {
        unsigned value = 0;
        for (unsigned j = 0; j < 4; ++j)
            value |= static_cast<unsigned>(static_cast<std::uint8_t>(levels[base + j])) << (8 * j);
        return value;
    };
    return {word(0), word(4), word(8), word(12)};
}
inline constexpr auto kXLevels = signed_table(rl::kX);
inline constexpr auto kYLevels = signed_table(rl::kY);

// Eight signed bytes packed into two 32-bit words for a single-instruction prmt.b32 decode (rot-lut225).
struct Words8 { unsigned lo, hi; };
constexpr Words8 table8(const std::array<std::int8_t, 8>& levels) {
    unsigned lo = 0, hi = 0;
    for (unsigned j = 0; j < 4U; ++j) {
        lo |= static_cast<unsigned>(128 + levels[j]) << (8U * j);
        hi |= static_cast<unsigned>(128 + levels[4U + j]) << (8U * j);
    }
    return {lo, hi};
}
constexpr Words8 signed_table8(const std::array<std::int8_t, 8>& levels) {
    unsigned lo = 0, hi = 0;
    for (unsigned j = 0; j < 4U; ++j) {
        lo |= static_cast<unsigned>(static_cast<std::uint8_t>(levels[j])) << (8U * j);
        hi |= static_cast<unsigned>(static_cast<std::uint8_t>(levels[4U + j])) << (8U * j);
    }
    return {lo, hi};
}

// The register tables of one pair format: biased bytes for the FP32 walk, signed bytes for the integer walk.
struct Tables325 {
    using Format = rl::device::Pair325;
    static constexpr auto x = kXTable, y = kYTable;
    static constexpr auto x_levels = kXLevels, y_levels = kYLevels;
};

template<class Base>
struct SparseWalk : Base {
    static constexpr bool kSparseOnly = true;
};

// Each half-warp owns one copy of both codebooks in registers. A lane
// holds one level per coordinate. Shuffles address the two 16-lane
// subgroups independently, including repeated or divergent selectors.
template <class Tables>
struct Warp32Of {
    // CUDA integer dot products reuse the decoded levels across a register tile.
    static constexpr unsigned kWidePairs = 16U;
    static constexpr unsigned kPanelBytes = 16U * 1024U;
    static_assert(Tables::Format::kTileBytes % sizeof(uint4) == 0U);

    // Four warps share the packed K panel. Copy each aligned vector once
    // before assigning the warps independent groups of routed pairs.
    template <unsigned M>
    __device__ static __forceinline__ void stage_panel(const std::uint8_t** tiles, std::size_t offset, std::size_t bytes) {
        extern __shared__ uint4 panel_words[];
        const auto words = bytes / sizeof(uint4);
        #pragma unroll
        for (unsigned m = 0; m < M; ++m) {
            const auto* src = reinterpret_cast<const uint4*>(tiles[m] + offset);
            auto* dst = panel_words + m * words;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
                ::strix::cuda_core::cp_async_16(dst + i, src + i, true);
#else
            for (unsigned i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
#endif
            tiles[m] = reinterpret_cast<const std::uint8_t*>(dst);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ::strix::cuda_core::cp_async_wait_all();
#endif
        __syncthreads();
    }
    __device__ static __forceinline__ void pdl_wait() { (void)::strix::cuda_core::pdl_wait(); }
    using Format = typename Tables::Format;
    template<class E>
    static bool supports_imma(const rl::device::WalkA8& w) {
        // Four-lane projections have one complete reduction per warp.
        // Keep smaller groups and ragged four-lane banks on the panel walk.
        const bool single = E::kMatrices == 1 && w.lane_shift == 2 && w.rows % 16 == 0;
        if (w.rows % 8 || (!single && w.lane_shift < 4)) return false;
        static std::atomic<int> supported[64][3]{};
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
        auto& entry = supported[device][single ? 2 : (w.lane_shift == 5)];
        int value = entry.load(std::memory_order_relaxed);
        if (!value) {
            cudaFuncAttributes attr{};
            const auto status = [&] {
                if constexpr (E::kMatrices == 1)
                    if (single) return cudaFuncGetAttributes(&attr, imma_walk<Warp32Of, E, 4, true>);
                return w.lane_shift == 4
                    ? cudaFuncGetAttributes(&attr, imma_walk<Warp32Of, E, 16>)
                    : cudaFuncGetAttributes(&attr, imma_walk<Warp32Of, E, 32>);
            }();
            if (status != cudaSuccess) return false;
            value = attr.binaryVersion >= 80 ? 1 : -1;
            entry.store(value, std::memory_order_relaxed);
        }
        return value > 0;
    }
    template<class E>
    static cudaError_t launch_imma(rl::device::WalkA8 w, dim3 grid, cudaStream_t stream)
        requires (!std::is_same_v<std::remove_cv_t<decltype(Tables::x)>, Words8>) {
        // The small-list pass also owns invalid experts and their poison stores.
        // Reuse the grid and burst planned with the cached SM count in launch_walk_a8.
        rl::device::walk_a8<SparseWalk<Warp32Of>, E, 4><<<grid, 128, 0, stream>>>(w);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
        // Exchange the second 16-pair fragment for a second N fragment.
        // Keep the 8-column schedule for banks with a ragged N=16 tail.
        if (w.rows % 16 == 0) {
            grid.x = w.rows / 16;
            grid.z = 2;
            if constexpr (E::kMatrices == 1) {
                if (w.lane_shift == 2) {
                    imma_walk<Warp32Of, E, 4, true><<<grid, 32, 0, stream>>>(w);
                    return cudaGetLastError();
                }
            }
            if (w.lane_shift == 4) imma_walk<Warp32Of, E, 16, true><<<grid, 128, 0, stream>>>(w);
            else imma_walk<Warp32Of, E, 32, true><<<grid, 256, 0, stream>>>(w);
            return cudaGetLastError();
        }
        grid.x = w.rows / 8;
        grid.z = 2;
        if (w.lane_shift == 4) imma_walk<Warp32Of, E, 16><<<grid, 128, 0, stream>>>(w);
        else imma_walk<Warp32Of, E, 32><<<grid, 256, 0, stream>>>(w);
        return cudaGetLastError();
    }
    float x, y;
    template <class T>
    __device__ static __forceinline__ float entry(T t, unsigned lane) {
        if constexpr (std::is_same_v<T, Words8>) {
            const unsigned u = __byte_perm(t.lo, t.hi, lane & 7U);
            return static_cast<float>(static_cast<int>(u & 255U) - 128);
        } else {
            const unsigned u = __byte_perm(lane & 8U ? t.c : t.a, lane & 8U ? t.d : t.b, lane & 7U);
            return static_cast<float>(static_cast<int>(u & 255U) - 128);
        }
    }
    __device__ explicit Warp32Of(unsigned lane) : x(entry(Tables::x, lane)), y(entry(Tables::y, lane)) {}
    __device__ static __forceinline__ unsigned uniform_panel(unsigned v) { return v; }
    template <unsigned D>
    __device__ static __forceinline__ float peer(float v) {
        return __shfl_xor_sync(0xffffffffU, v, D);
    }
    __device__ static __forceinline__ float widen(unsigned bits) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    }
    template <bool Y>
    __device__ __forceinline__ float4 lookup(unsigned codes, float scale) const {
        const float level = Y ? y : x;
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(Tables::x)>, Words8>) {
            return make_float4(__shfl_sync(0xffffffffU, level, static_cast<int>(codes & 7U), 8) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 8U) & 7U), 8) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 16U) & 7U), 8) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 24U) & 7U), 8) * scale);
        } else {
            return make_float4(__shfl_sync(0xffffffffU, level, static_cast<int>(codes & 15U), 16) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 8U) & 15U), 16) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 16U) & 15U), 16) * scale,
                               __shfl_sync(0xffffffffU, level, static_cast<int>((codes >> 24U) & 15U), 16) * scale);
        }
    }
    // Four selectors, one per byte, to their four signed level bytes via __byte_perm / prmt.b32.
    template <bool Y>
    __device__ static __forceinline__ unsigned levels(unsigned nibbles) {
        constexpr auto t = Y ? Tables::y_levels : Tables::x_levels;
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(t)>, Words8>) {
            // Direct single-instruction 8-byte permute (no second prmt, no 0xba98 sign mask, no blend).
            const unsigned sel = __byte_perm(nibbles | (nibbles >> 4U), 0U, 0x4420U);
            unsigned out = 0;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(t.lo), "r"(t.hi), "r"(sel));
            return out;
        } else {
            // Keeping bit 3 clear lets ptxas skip the 0x7777 mask on prmt and CSE sel across X/Y in rot-lut275.
            const unsigned lo3 = nibbles & 0x07070707U;
            const unsigned sel = __byte_perm(lo3 | (lo3 >> 4U), 0U, 0x4420U);
            unsigned lo = 0, hi = 0, mask = 0;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(t.a), "r"(t.b), "r"(sel));
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(t.c), "r"(t.d), "r"(sel));
            asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(nibbles << 4U));
            return (hi & mask) | (lo & ~mask);
        }
    }
    __device__ static __forceinline__ int dot4(unsigned levels, unsigned codes, int sum) {
        return __dp4a(static_cast<int>(levels), static_cast<int>(codes), sum);
    }
};
using Warp32 = Warp32Of<Tables325>;

struct Runtime {
    using Grid = dim3;
    using Error = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr Error invalid = cudaErrorInvalidValue, success = cudaSuccess;
    static Error last_error() { return cudaGetLastError(); }
    static unsigned multiprocessor_count() { return ::strix::cuda::arch::multiprocessor_count(); }
    template <class... KArgs, class... Args>
    static Error launch_pdl(void (*kernel)(KArgs...), Grid grid, unsigned block, std::size_t smem, Stream stream,
                            Args... args) {
        return ::strix::cuda_core::launch_pdl_smem_if(::strix::cuda::arch::has_pdl(), kernel, grid, dim3(block), smem,
                                                      stream, args...);
    }
};

}  // namespace strix::cuda::core::rot_lut325
