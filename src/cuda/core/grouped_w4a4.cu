#include "grouped_w4a4.hpp"

#include "core/streaming_weight_load.hpp"

#include "arch/sm120/grouped_w4a4.cuh"
#include "../arch/native_nvfp4.hpp"
#include "strix/env_flags.hpp"

#include <cuda_fp8.h>

namespace strix::cuda::core::grouped_w4a4 {
namespace {
namespace contract = ::strix::moe_core::grouped_w4a4;

namespace mx = ::strix::moe_core::grouped_mxfp8;
namespace packed = ::strix::weight::microscaled;
namespace step = ::strix::cuda_core::resident_tail;

[[maybe_unused]] __device__ __forceinline__ unsigned quantize_four(const float* x, float inv) {
    const auto code = [inv](float a) {
        return isfinite(a) ? static_cast<unsigned>(__nv_cvt_float_to_fp8(a * inv, __NV_SATFINITE, __NV_E4M3)) : 0x7FU;
    };
    return code(x[0]) | (code(x[1]) << 8U) | (code(x[2]) << 16U) | (code(x[3]) << 24U);
}

// Four warps share a 16-output weight panel and own disjoint groups of eight
// routed rows. A quad packs one K32 activation group on the fly.
__global__ void __launch_bounds__(128) mxfp8_projection(::strix::moe_core::grouped_microscaled::Args a, bool overlap) {
    step::enter_if(overlap);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if ((a.failure && *a.failure != 0U) || (a.tile_count && blockIdx.z >= *a.tile_count)) return;
    const auto tile = a.tiles[blockIdx.z];
    const unsigned rr = blockIdx.y * mx::kRows + (threadIdx.x / 32U) * 8U;
    if (rr >= tile.rows) return;
    const unsigned lane = threadIdx.x % 32U, g = lane / 4U, t = lane % 4U, o = blockIdx.x * mx::kOutputs;
    const auto row0 = packed::physical_row(tile.weights.row_order, tile.weights.rows, o + g);
    const auto row1 = packed::physical_row(tile.weights.row_order, tile.weights.rows, o + g + 8U);
    const auto* code0 = tile.weights.codes + row0 * a.inputs;
    const auto* code1 = tile.weights.codes + row1 * a.inputs;
    const auto* scale0 = tile.weights.block_scales + row0 * (a.inputs / mx::kGroup);
    const auto* scale1 = tile.weights.block_scales + row1 * (a.inputs / mx::kGroup);
    const auto* input = rr + g < tile.rows ? tile.input + std::size_t{rr + g} * tile.input_row : nullptr;
    float c[4] = {};
    for (unsigned k = 0; k < a.inputs; k += mx::kGroup) {
        float x[8] = {};
        if (input) {
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                x[j] = __uint_as_float(unsigned(input[k + 4U * t + j]) << 16U);
                x[j + 4U] = __uint_as_float(unsigned(input[k + 16U + 4U * t + j]) << 16U);
            }
        }
        float amax = 0.0F;
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j)
            if (isfinite(x[j])) amax = fmaxf(amax, fabsf(x[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
        const int exp = mx::activation_exponent(amax);
        const float inv = ::strix::weight::scalar_float::pow2f(-exp);
        const unsigned b0 = quantize_four(x, inv), b1 = quantize_four(x + 4, inv);
        const unsigned a0 = ::strix::core::streaming_weight_load(reinterpret_cast<const unsigned*>(code0 + k + 4U * t), overlap);
        const unsigned a1 = ::strix::core::streaming_weight_load(reinterpret_cast<const unsigned*>(code1 + k + 4U * t), overlap);
        const unsigned a2 = ::strix::core::streaming_weight_load(reinterpret_cast<const unsigned*>(code0 + k + 16U + 4U * t), overlap);
        const unsigned a3 = ::strix::core::streaming_weight_load(reinterpret_cast<const unsigned*>(code1 + k + 16U + 4U * t), overlap);
        // With selector {0,0}, the first two lanes of a quad supply the
        // row scales g and g+8. The first lane supplies column g's scale.
        const unsigned sa = (t & 1U) ? scale1[k / mx::kGroup] : scale0[k / mx::kGroup];
        const unsigned sb = static_cast<unsigned>(exp + 127);
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    }
    for (unsigned i = 0; i < 2U; ++i) {
        const unsigned row = rr + 2U * t + i;
        if (row < tile.rows) {
            float* dst = tile.output + std::size_t{row} * tile.output_row + o + g;
            dst[0] = c[i]; dst[8] = c[i + 2U];
        }
    }
#else
    (void)a;
    asm volatile("trap;");
#endif
}


template <class T>
cudaError_t quantize_rows(const contract::QuantizeArgs<T>& args, cudaStream_t stream, contract::ScaleRule rule) {
    if (!args.source || args.rows == 0U || args.source_row < args.width ||
        reinterpret_cast<std::uintptr_t>(args.source) % 16U != 0U || (args.source_row * sizeof(T)) % 16U != 0U ||
        !contract::fits_quantize(args.output, args.width, args.terms))
        return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const auto kernel = args.terms == 2U
        ? (rule == contract::ScaleRule::mse ? sm120::quantize_rows<T, true, 2U> : sm120::quantize_rows<T, false, 2U>)
        : (rule == contract::ScaleRule::mse ? sm120::quantize_rows<T, true> : sm120::quantize_rows<T>);
    return step::launch_step(kernel, (args.rows + 7U) / 8U, 256, 0, stream, args);
}

bool decode_weight_evict_first_enabled() {
    static const bool enabled = ::strix::env_flag_default_on("STRIX_CUDA_MOE_BLOCK_SCALED_EVICT_FIRST");
    return enabled;
}

template <unsigned Terms, unsigned Outputs, unsigned Rows, unsigned Stages, bool MxFp8 = false, bool Activate = false>
cudaError_t launch_projection(const contract::Args& args, cudaStream_t stream) {
    using Layout = sm120::TileLayout<Outputs, Rows>;
    constexpr unsigned smem = sm120::tile_smem_bytes(Outputs, Rows, Stages, Terms);
    if constexpr (smem > sm120::kMaxSharedBytes) {
        return cudaErrorNotSupported;
    } else {
        const unsigned slices = ::strix::moe_core::grouped_microscaled::tile_row_slices(
            args.tiles.max_tile_rows, contract::kMaxTileRows, Rows);
        const dim3 grid(args.tiles.outputs / Outputs, slices, args.tiles.count);
        auto kernel = sm120::projection<Terms, Outputs, Rows, Stages, MxFp8, Activate>;
        if constexpr (Terms == 1U && Outputs == contract::kTileOutputs && Stages == contract::decode_tile_stages(Rows)) {
            if (args.adaptive_decode_rows && decode_weight_evict_first_enabled())
                kernel = sm120::projection<Terms, Outputs, Rows, Stages, MxFp8, Activate, true>;
        }
        if (smem > sm120::kDefaultSharedBytes || !args.adaptive_decode_rows) {
            const auto attr = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            if (attr != cudaSuccess) return attr;
        }
        return step::launch_step(kernel, grid, Layout::threads, smem, stream, args);
    }
}

template <unsigned Terms, unsigned Outputs, unsigned Rows>
cudaError_t launch_stages(const contract::Args& args, cudaStream_t stream) {
    switch (args.tile.stages) {
        case 2U: return launch_projection<Terms, Outputs, Rows, 2U>(args, stream);
        case 3U: return launch_projection<Terms, Outputs, Rows, 3U>(args, stream);
        case 4U: return launch_projection<Terms, Outputs, Rows, 4U>(args, stream);
        default: return launch_projection<Terms, Outputs, Rows, sm120::stage_count(Terms)>(args, stream);
    }
}

template <unsigned Terms>
cudaError_t launch_tile(const contract::Args& args, cudaStream_t stream) {
    if (args.tile.outputs == 64U)
        return args.tile.rows == 64U ? launch_stages<Terms, 64U, 64U>(args, stream)
                                     : launch_stages<Terms, 64U, 128U>(args, stream);
    if (args.tile.rows == 16U) return launch_projection<Terms, 128U, 16U, 2U>(args, stream);
    if (args.tile.rows == 32U) return launch_projection<Terms, 128U, 32U, 2U>(args, stream);
    return args.tile.rows == 64U ? launch_stages<Terms, 128U, 64U>(args, stream)
                                 : launch_stages<Terms, 128U, 128U>(args, stream);
}
template <bool MxFp8, bool Activate>
cudaError_t launch_block_scaled_tile(const contract::Args& args, cudaStream_t stream) {
    static_assert(sm120::kRows == contract::kTileRows && sm120::kOutputs == contract::kTileOutputs &&
                  sm120::kStages == contract::decode_tile_stages(sm120::kRows));
    switch (args.tile.rows) {
        case 16U: return launch_projection<1U, sm120::kOutputs, 16U, contract::decode_tile_stages(16U), MxFp8, Activate>(args, stream);
        case 32U: return launch_projection<1U, sm120::kOutputs, 32U, contract::decode_tile_stages(32U), MxFp8, Activate>(args, stream);
        case 64U: return launch_projection<1U, sm120::kOutputs, 64U, contract::decode_tile_stages(64U), MxFp8, Activate>(args, stream);
        default: return launch_projection<1U, sm120::kOutputs, sm120::kRows, sm120::kStages, MxFp8, Activate>(args, stream);
    }
}
}  // namespace

cudaError_t quantize(const contract::QuantizeArgs<float>& args, cudaStream_t stream, contract::ScaleRule rule) {
    return quantize_rows(args, stream, rule);
}
cudaError_t quantize(const contract::QuantizeArgs<std::uint16_t>& args, cudaStream_t stream, contract::ScaleRule rule) {
    return quantize_rows(args, stream, rule);
}

cudaError_t launch(const contract::Args& args, cudaStream_t stream) {
    if (!contract::fits(args)) return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const auto submit = [&](const contract::Args& work) {
        if (work.store_bf16_activation) return launch_block_scaled_tile<false, true>(work, stream);
        return work.terms == 2U ? launch_tile<2U>(work, stream) : launch_tile<1U>(work, stream);
    };
    auto selected = args;
    static const bool rows64 = ::strix::env_flag_default_off("STRIX_CUDA_MOE_NVFP4_ROWS64");
    selected.tile = contract::select_decode_tile(args.tile, args.tiles.max_tile_rows,
        args.adaptive_decode_rows && contract::adaptive_decode_rows_enabled());
    if (rows64 && !args.adaptive_decode_rows && args.tile == contract::Tile{} &&
        ((args.tiles.max_tile_rows != 0U && args.tiles.max_tile_rows <= 64U) ||
         (args.tiles.mean_tile_rows != 0U && args.tiles.mean_tile_rows <= 64U)))
        selected.tile.rows = 64U;
    const auto status = submit(selected);
    if (status != cudaErrorNotSupported || selected.tile == contract::Tile{}) return status;
    auto incumbent = args;
    incumbent.tile = {};
    return contract::fits(incumbent) ? submit(incumbent) : status;
}

bool native_mxfp8_supported() { return arch::native_nvfp4_status() == cudaSuccess; }

cudaError_t launch_mxfp8(const ::strix::moe_core::grouped_microscaled::Args& a, cudaStream_t stream) {
    if (!mx::fits(a)) return cudaErrorInvalidValue;
    if (const auto status = arch::native_nvfp4_status(); status != cudaSuccess) return status;
    const unsigned slices = 1U + (a.max_tile_rows - 1U) / mx::kRows;
    if (slices > 65535U) return cudaErrorInvalidConfiguration;
    return step::launch_step(mxfp8_projection, dim3(a.outputs / mx::kOutputs, slices, a.count), 128, 0, stream, a);
}

cudaError_t quantize_mxfp8(const contract::QuantizeArgs<float>& args, cudaStream_t stream) {
    if (!args.source || args.rows == 0U || args.rows > 65535U || args.source_row < args.width || args.terms != 1U ||
        !contract::fits_mxfp8_image(args.output, args.width))
        return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const dim3 grid((args.width / contract::kMxGroup + 7U) / 8U, args.rows);
    return step::launch_step(sm120::quantize_mxfp8, grid, 256, 0, stream, args);
}

cudaError_t launch_mxfp8_image(const contract::Args& args, cudaStream_t stream) {
    if (!contract::fits_mxfp8(args)) return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    auto selected = args;
    selected.tile.rows = contract::select_decode_tile(args.tile, args.tiles.max_tile_rows,
        args.adaptive_decode_rows && contract::adaptive_decode_rows_enabled()).rows;
    return args.activated.codes ? launch_block_scaled_tile<true, true>(selected, stream)
                                : launch_block_scaled_tile<true, false>(selected, stream);
}

}  // namespace strix::cuda::core::grouped_w4a4
