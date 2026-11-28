#pragma once

#include "fp8_mma.cuh"
#include "../arch/sm120/nvfp4_mma.cuh"
#include "../ptx.cuh"

#include "strix/lowprec/contract.hpp"

#include <cuda_fp16.h>

#include <type_traits>

namespace strix::cuda::core::lowprec {
namespace lp = ::strix::lowprec;
namespace formats = ::strix::weight;

namespace detail {

// Format-specific readers provide the words for the same m16n8 register
// layout. Each warp owns one output tile, including partial M and N tiles.
struct WarpTile {
    std::size_t m, n;
    unsigned group, lane_in_group;

    __device__ unsigned m_offset(unsigned slot) const { return group + 8U * (slot >> 1U); }
    __device__ unsigned n_offset(unsigned slot) const { return 2U * lane_in_group + (slot & 1U); }

    template <unsigned ElementsPerWord, class ReadA, class ReadB>
    __device__ void fragments(std::uint32_t (&a)[4], std::uint32_t (&b)[2], ReadA read_a, ReadB read_b) const {
        const auto col = ElementsPerWord * lane_in_group;
        const auto hi = col + 4U * ElementsPerWord;
        a[0] = read_a(m + group, col);
        a[1] = read_a(m + group + 8U, col);
        a[2] = read_a(m + group, hi);
        a[3] = read_a(m + group + 8U, hi);
        b[0] = read_b(n + group, col);
        b[1] = read_b(n + group, hi);
    }
};

template <unsigned Bytes>
__device__ __forceinline__ std::uint32_t load_word(const std::uint8_t* bytes) {
    std::uint32_t result = 0U;
#pragma unroll
    for (unsigned i = 0; i < Bytes; ++i)
        result |= std::uint32_t{bytes[i]} << (8U * i);
    return result;
}

template <unsigned Bytes>
__device__ __forceinline__ void store_word(std::uint8_t* bytes, std::uint32_t value) {
#pragma unroll
    for (unsigned i = 0; i < Bytes; ++i)
        bytes[i] = static_cast<std::uint8_t>(value >> (8U * i));
}

template <lp::Format Format>
__device__ __forceinline__ std::uint32_t read_native(lp::OperandView view, std::size_t row, std::size_t rows,
                                                    std::size_t k, std::size_t end) {
    constexpr bool nibble = Format == lp::Format::nvfp4;
    constexpr bool half = Format == lp::Format::bf16 || Format == lp::Format::fp16;
    constexpr unsigned elements = nibble ? 8U : half ? 2U : 4U;
    if (row >= rows || k >= end) return 0U;
    const auto* data = static_cast<const std::uint8_t*>(view.data) + row * view.row_stride_bytes;
    if constexpr (nibble) {
        if (k % 2U == 0U && end - k >= elements) return load_word<4>(data + k / 2U);
    } else if (view.column_stride_bytes == (half ? 2U : 1U) && end - k >= elements) {
        return load_word<4>(data + k * view.column_stride_bytes);
    }
    constexpr lp::Operand operand{Format};
    std::uint32_t result = 0U;
#pragma unroll
    for (unsigned i = 0; i < elements && i < end - k; ++i)
        result |= lp::operand::raw_code({operand, view}, row, k + i) << ((32U / elements) * i);
    return result;
}

__device__ __forceinline__ std::uint32_t nvfp4_scales(lp::OperandView view, std::size_t row, std::size_t rows,
                                                    std::size_t k, std::size_t end) {
    constexpr lp::Operand operand{lp::Format::nvfp4};
    constexpr auto group_size = operand.scales.group_size;
    if (row >= rows) return 0U;
    std::uint32_t packed = 0U;
#pragma unroll
    for (unsigned j = 0; j < 4U && j * group_size < end - k; ++j)
        packed |= lp::operand::raw_scale({operand, view}, row, k + j * group_size) << (8U * j);
    return packed;
}

__device__ __forceinline__ float nvfp4_outer(lp::Scale scale, lp::OperandView view, std::size_t row) {
    return view.outer_scales[scale.outer == lp::ScaleGranularity::row ? row : 0U];
}

__device__ __forceinline__ void store_output(lp::OutputView output, lp::Format format,
                                             std::size_t row, std::size_t col, float value) {
    auto* dst = static_cast<std::uint8_t*>(output.data) + row * output.row_stride_bytes;
    if (format == lp::Format::fp32) {
        store_word<4>(dst + col * 4U, __float_as_uint(value));
        return;
    }
    const auto bits = format == lp::Format::bf16 ? formats::scalar_float::bf16_encode(value)
                                                : __half_as_ushort(__float2half_rn(value));
    store_word<2>(dst + col * 2U, bits);
}

__device__ __forceinline__ void store_output(lp::OutputView output, lp::Format,
                                             std::size_t row, std::size_t col, std::int32_t value) {
    auto* dst = static_cast<std::uint8_t*>(output.data) + row * output.row_stride_bytes + col * 4U;
    store_word<4>(dst, static_cast<std::uint32_t>(value));
}

__device__ __forceinline__ std::size_t scale_span(lp::Scale scale, std::size_t k, std::size_t left) {
    if (scale.granularity == lp::ScaleGranularity::channel) return 1U;
    if (scale.granularity != lp::ScaleGranularity::group) return left;
    const auto remaining = scale.group_size - k % scale.group_size;
    return remaining < left ? remaining : left;
}

template <lp::Format Format, bool Dequantize = false>
struct HalfTile {
    using Acc = float;

    __device__ static std::uint32_t word(lp::Operand operand, lp::OperandView view, std::size_t row,
                                          std::size_t rows, std::size_t k, std::size_t end) {
        if constexpr (Dequantize) {
            if (row >= rows || k >= end) return 0U;
            const auto lo = formats::scalar_float::bf16_encode(lp::operand::value({operand, view}, row, k));
            const auto hi = end - k > 1U ? formats::scalar_float::bf16_encode(lp::operand::value({operand, view}, row, k + 1U)) : 0U;
            return std::uint32_t{lo} | (std::uint32_t{hi} << 16U);
        } else {
            return read_native<Format>(view, row, rows, k, end);
        }
    }

    __device__ static void run(WarpTile tile, lp::GemmQArgs args, lp::GemmQContract contract, float (&acc)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        for (std::size_t base = 0U; base < args.k; base += 16U) {
            std::uint32_t a[4], b[2];
            tile.fragments<2U>(a, b,
                [&](std::size_t row, unsigned k) { return word(contract.a, args.a, row, args.m, base + k, args.k); },
                [&](std::size_t row, unsigned k) { return word(contract.b, args.b, row, args.n, base + k, args.k); });
            if constexpr (Format == lp::Format::bf16)
                ptx::mma_bf16(acc, a[0], a[1], a[2], a[3], b[0], b[1]);
            else
                ptx::mma_f16(acc, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
#else
        // An older image can still execute the BF16-value fallback.
        for (unsigned slot = 0; slot < 4U; ++slot) {
            const auto row = tile.m + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
            if (row >= args.m || col >= args.n) continue;
            for (std::size_t k = 0; k < args.k; ++k) {
                float a = lp::operand::value({contract.a, args.a}, row, k), b = lp::operand::value({contract.b, args.b}, col, k);
                if constexpr (Dequantize) {
                    a = formats::scalar_float::bf16_round(a);
                    b = formats::scalar_float::bf16_round(b);
                }
                acc[slot] = __fmaf_rn(a, b, acc[slot]);
            }
        }
#endif
    }
};

template <lp::Format A, lp::Format B>
struct Fp8Tile {
    using Acc = float;

    __device__ static void run(WarpTile tile, lp::GemmQArgs args, lp::GemmQContract contract, float (&acc)[4]) {
        for (std::size_t k = 0; k < args.k;) {
            const auto a_span = scale_span(contract.a.scales, k, args.k - k);
            const auto b_span = scale_span(contract.b.scales, k, args.k - k);
            const auto end = k + (a_span < b_span ? a_span : b_span);
            float dot[4] = {};
            for (std::size_t base = k; base < end; base += 32U) {
                std::uint32_t a[4], b[2];
                tile.fragments<4U>(a, b,
                    [&](std::size_t row, unsigned j) { return read_native<A>(args.a, row, args.m, base + j, end); },
                    [&](std::size_t row, unsigned j) { return read_native<B>(args.b, row, args.n, base + j, end); });
                constexpr bool a_e5m2 = A == lp::Format::fp8_e5m2, b_e5m2 = B == lp::Format::fp8_e5m2;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
                constexpr bool sm120_kind = !a_e5m2 && !b_e5m2;
#else
                constexpr bool sm120_kind = false;
#endif
                mma_fp8<a_e5m2, b_e5m2, sm120_kind>(dot, a, b[0], b[1]);
            }
#pragma unroll
            for (unsigned slot = 0U; slot < 4U; ++slot) {
                const auto row = tile.m + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
                if (row < args.m && col < args.n) {
                    const auto scale = __fmul_rn(lp::operand::scale({contract.a, args.a}, row, k),
                                                lp::operand::scale({contract.b, args.b}, col, k));
                    acc[slot] = __fmaf_rn(dot[slot], scale, acc[slot]);
                }
            }
            k = end;
        }
    }
};

struct Nvfp4Tile {
    using Acc = float;

    __device__ static void run(WarpTile tile, lp::GemmQArgs args, lp::GemmQContract contract, float (&acc)[4]) {
        for (std::size_t base = 0; base < args.k; base += 64U) {
            std::uint32_t a[4], b[2];
            tile.fragments<8U>(a, b,
                [&](std::size_t row, unsigned k) { return read_native<lp::Format::nvfp4>(args.a, row, args.m, base + k, args.k); },
                [&](std::size_t row, unsigned k) { return read_native<lp::Format::nvfp4>(args.b, row, args.n, base + k, args.k); });
            const auto sa = nvfp4_scales(args.a, tile.m + tile.group + 8U * (tile.lane_in_group & 1U), args.m, base, args.k);
            const auto sb = nvfp4_scales(args.b, tile.n + tile.group, args.n, base, args.k);
            nvfp4::mma_detail::m16n8k64(acc, a[0], a[1], a[2], a[3], b[0], b[1], sa, sb);
        }
#pragma unroll
        for (unsigned slot = 0U; slot < 4U; ++slot) {
            const auto row = tile.m + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
            if (row < args.m && col < args.n)
                acc[slot] = __fmul_rn(acc[slot], __fmul_rn(nvfp4_outer(contract.a.scales, args.a, row),
                                                          nvfp4_outer(contract.b.scales, args.b, col)));
        }
    }
};

template <bool RawDot>
struct Int8Tile {
    using Acc = std::conditional_t<RawDot, std::int32_t, float>;

    __device__ static void run(WarpTile tile, lp::GemmQArgs args, lp::GemmQContract contract, Acc (&acc)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        for (std::size_t k = 0; k < args.k;) {
            auto end = args.k;
            if constexpr (!RawDot) {
                const auto a_span = scale_span(contract.a.scales, k, args.k - k);
                const auto b_span = scale_span(contract.b.scales, k, args.k - k);
                end = k + (a_span < b_span ? a_span : b_span);
            }
            std::int32_t dot[4] = {};
            for (std::size_t base = k; base < end; base += 32U) {
                std::uint32_t a[4], b[2];
                tile.fragments<4U>(a, b,
                    [&](std::size_t row, unsigned j) { return read_native<lp::Format::int8>(args.a, row, args.m, base + j, end); },
                    [&](std::size_t row, unsigned j) { return read_native<lp::Format::int8>(args.b, row, args.n, base + j, end); });
                int partial[4];
                ptx::mma_s8(make_uint4(a[0], a[1], a[2], a[3]), static_cast<int>(b[0]), static_cast<int>(b[1]), partial);
#pragma unroll
                for (unsigned slot = 0; slot < 4U; ++slot) dot[slot] += partial[slot];
            }
#pragma unroll
            for (unsigned slot = 0; slot < 4U; ++slot) {
                if constexpr (RawDot) {
                    acc[slot] = dot[slot];
                } else {
                    const auto row = tile.m + tile.m_offset(slot), col = tile.n + tile.n_offset(slot);
                    if (row < args.m && col < args.n) {
                        const auto scale = __fmul_rn(lp::operand::scale({contract.a, args.a}, row, k),
                                                    lp::operand::scale({contract.b, args.b}, col, k));
                        acc[slot] = __fmaf_rn(__int2float_rn(dot[slot]), scale, acc[slot]);
                    }
                }
            }
            k = end;
        }
#else
        (void)tile;
        (void)args;
        (void)contract;
        (void)acc;
        __trap();
#endif
    }
};

inline constexpr unsigned kWarpsPerBlock = 4U;
inline constexpr unsigned kWarpSize = 32U;
inline constexpr unsigned kTileM = 16U;
inline constexpr unsigned kTileN = 8U;

template <class TileBody>
__global__ void gemm_kernel(lp::GemmQArgs args, lp::GemmQContract contract, std::size_t n_tiles) {
    const std::size_t tile_index = std::size_t{blockIdx.x} * kWarpsPerBlock + threadIdx.x / kWarpSize;
    const auto m = (tile_index / n_tiles) * kTileM;
    if (m >= args.m) return;
    const auto n = (tile_index % n_tiles) * kTileN;
    const auto lane = threadIdx.x % kWarpSize;
    const WarpTile tile{m, n, lane / 4U, lane % 4U};
    typename TileBody::Acc acc[4] = {};
    TileBody::run(tile, args, contract, acc);
#pragma unroll
    for (unsigned slot = 0; slot < 4U; ++slot) {
        const auto row = m + tile.m_offset(slot);
        const auto col = n + tile.n_offset(slot);
        if (row < args.m && col < args.n)
            store_output(args.output, contract.output, row, col, acc[slot]);
    }
}

}  // namespace detail
}  // namespace strix::cuda::core::lowprec
