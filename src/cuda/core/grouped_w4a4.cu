#include "grouped_w4a4.hpp"

#include "core/streaming_weight_load.hpp"

#include "arch/sm120/grouped_w4a4.cuh"
#include "arch/sm120/grouped_mxfp8.cuh"
#include "arch/sm120/expert_tile_plan.cuh"
#include "moe_core/expert_small_m.hpp"
#include "../arch/native_nvfp4.hpp"
#include "strix/env_flags.hpp"

#include <cuda_fp8.h>
#include <cstdio>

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
bool quantize_admitted(const contract::QuantizeArgs<T>& args) {
    return args.source && args.rows != 0U && args.source_row >= args.width &&
           reinterpret_cast<std::uintptr_t>(args.source) % 16U == 0U && (args.source_row * sizeof(T)) % 16U == 0U &&
           contract::fits_quantize(args.output, args.width, args.terms);
}

template <class T>
cudaError_t quantize_rows(const contract::QuantizeArgs<T>& args, cudaStream_t stream, contract::ScaleRule rule) {
    if (!quantize_admitted(args)) return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const auto kernel = args.terms == 2U
        ? (rule == contract::ScaleRule::mse ? sm120::quantize_rows<T, true, 2U> : sm120::quantize_rows<T, false, 2U>)
        : (rule == contract::ScaleRule::mse ? sm120::quantize_rows<T, true> : sm120::quantize_rows<T>);
    return step::launch_step(kernel, (args.rows + 7U) / 8U, 256, 0, stream, args);
}

// Keep the small-M incumbent unless explicitly requested. The older CSR
// projection has its own qualified default for the same cache-policy key.
bool small_m_evict_first() {
    static const bool enabled = [] {
        const char* v = ::strix::envcfg::text("STRIX_CUDA_MOE_BLOCK_SCALED_EVICT_FIRST");
        return v && (std::string_view(v) == "1" || std::string_view(v) == "true" || std::string_view(v) == "on");
    }();
    return enabled;
}

bool decode_weight_evict_first_enabled() {
    static const bool enabled = ::strix::env_flag_default_on("STRIX_CUDA_MOE_BLOCK_SCALED_EVICT_FIRST");
    return enabled;
}

template <unsigned Terms, unsigned Outputs, unsigned Rows, unsigned Stages, bool MxFp8 = false, bool Activate = false,
          unsigned Panels = 1U>
cudaError_t launch_projection(const contract::Args& args, cudaStream_t stream) {
    constexpr auto threads = sm120::transfer_threads<Outputs, Rows, Panels>;
    constexpr unsigned smem = sm120::tile_smem_bytes(Outputs, Rows, Stages, Terms, Panels);
    if constexpr (smem > sm120::kMaxSharedBytes) {
        return cudaErrorNotSupported;
    } else {
        const unsigned slices = ::strix::moe_core::grouped_microscaled::tile_row_slices(
            args.tiles.max_tile_rows, contract::kMaxTileRows, Rows);
        const dim3 grid(args.tiles.outputs / Outputs, slices, args.tiles.count);
        auto kernel = sm120::projection<Terms, Outputs, Rows, Stages, MxFp8, Activate, false, Panels>;
        bool evict_first = false;
        if constexpr (Terms == 1U && ((Outputs == contract::kTileOutputs && Stages == contract::decode_tile_stages(Rows)) ||
                                        Panels == 2U)) {
            evict_first = args.adaptive_decode_rows && decode_weight_evict_first_enabled();
            if (evict_first)
                kernel = sm120::projection<Terms, Outputs, Rows, Stages, MxFp8, Activate, true, Panels>;
        }
        if (smem > sm120::kDefaultSharedBytes || !args.adaptive_decode_rows) {
            const auto attr = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            if (attr != cudaSuccess) return attr;
        }
        const auto status = step::launch_step(kernel, grid, threads, smem, stream, args);
        static const bool trace = ::strix::env_flag_default_off("STRIX_DECODE_GRAPH_STATS");
        if (trace && args.adaptive_decode_rows && status == cudaSuccess) {
            static thread_local bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr, "strix-cuda-moe-weight-load/v1 format=%s projection=%s m=%u n=%u stages=%u cache=%s\n",
                             MxFp8 ? "mxfp8" : "nvfp4", Activate ? "gate-up" : "projection", Rows, Outputs, Stages,
                             evict_first ? "l2-evict-first-codes-and-scales" : "ordinary");
            }
        }
        return status;
    }
}

template <bool Activate>
cudaError_t launch_narrow_decode_tile(const contract::Args& args, cudaStream_t stream) {
    if constexpr (!Activate) {
        if (args.tile.outputs == 32U) return launch_projection<1U, 32U, 16U, 3U, false, false, 2U>(args, stream);
    }
    switch (args.tile.rows) {
        case 16U: return launch_projection<1U, 64U, 16U, 3U, false, Activate, 2U>(args, stream);
        case 64U: return launch_projection<1U, 64U, 64U, 3U, false, Activate, 2U>(args, stream);
        default: return launch_projection<1U, 64U, 128U, 3U, false, Activate, 2U>(args, stream);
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
        if (work.tile.input_panels == 2U)
            return work.store_bf16_activation ? launch_narrow_decode_tile<true>(work, stream)
                                              : launch_narrow_decode_tile<false>(work, stream);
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

namespace {
namespace small = ::strix::moe_core::expert_small_m;
namespace etp = ::strix::moe_core::expert_tile_plan;
namespace mx8 = ::strix::cuda::core::grouped_mxfp8::sm120;

// Sorted row s -> token (gate-up image row), the combine's [token][expert asc] -> sorted row, and the route weight of sorted
// row s copied from the CSR grouped row of the same (token, expert): the combine sums the same weights in the same order.
struct SmallMMap {
    const unsigned* ids{};
    unsigned top_k{}, experts{}, padded{};
    const unsigned* sorted{};
    const std::uint32_t* csr_combine{};
    const float* csr_weights{};
    unsigned* token_of{};
    std::uint32_t* combine{};
    float* weights{};
    const unsigned* failure{};
};
__device__ __forceinline__ void small_m_map(const SmallMMap& m, unsigned s) {
    if (s >= m.padded || (m.failure && *m.failure != 0U)) return;
    const unsigned a = m.sorted[s];
    if (a == etp::kEmpty) {
        m.token_of[s] = 0U;
        m.weights[s] = 0.0F;
        return;
    }
    const unsigned t = a / m.top_k, e = m.ids[a];
    unsigned j = 0U;
    for (unsigned k = 0; k < m.top_k; ++k) {
        const unsigned id = m.ids[t * m.top_k + k];
        j += (id < m.experts && id < e) ? 1U : 0U;
    }
    m.combine[t * m.top_k + j] = s;
    m.weights[s] = m.csr_weights[m.csr_combine[t * m.top_k + j]];
    m.token_of[s] = t;
}

// Device ExpertWeights {gate_up, down} -> the MXFP8 body's expert descriptors (contiguous row order is admitted at bind).
__device__ __forceinline__ void small_m_mx_experts(const packed::PackedMatrix* matrices, unsigned experts, mx8::Expert* gate,
                                                   mx8::Expert* down, unsigned e) {
    if (e >= experts) return;
    const auto& g = matrices[2U * e];
    const auto& d = matrices[2U * e + 1U];
    gate[e] = mx8::Expert{g.codes, g.block_scales, g.outer_scale};
    down[e] = mx8::Expert{d.codes, d.block_scales, d.outer_scale};
}
static_assert(sizeof(mx8::Expert) <= small::kMxExpertBytes, "arena reserves kMxExpertBytes per MXFP8 expert");

// Everything between the tile plan build and the gate-up projection, as one launch over disjoint 256-thread block ranges:
// [0, map) the sorted-row map; NVFP4: [map, +nv) the token quantization (8 rows per block), then the gate-up and the down
// descriptors (one thread per tile each); MXFP8: [map, +experts) the expert table, then the token quantization (block
// (x, row) flattened as row * mx_x + x). Every range runs the body of the launch it replaces on the same block / thread
// index, and no range reads what another writes (disjoint arena regions, all inputs are earlier launches' outputs), so the
// written bytes are those of the separate launches. One PDL wait for the whole prologue.
struct SmallMPrologue {
    SmallMMap map{};
    unsigned map_blocks{};
    contract::QuantizeArgs<float> nv{};
    unsigned nv_blocks{};
    sm120::PlanDescriptorArgs gate{}, down{};
    unsigned descriptor_blocks{};
    const packed::PackedMatrix* matrices{};
    mx8::Expert* mx_gate{};
    mx8::Expert* mx_down{};
    unsigned expert_blocks{};
    mx8::QuantizeArgs<float> mx{};
    unsigned mx_x{};
    unsigned* arrivals{};
    unsigned arrival_count{}, arrival_blocks{};
};
constexpr unsigned kPrologueThreads = 256U;

template <bool Mx, bool Mse, bool Fused>
__global__ void __launch_bounds__(kPrologueThreads) small_m_prologue(const SmallMPrologue a, bool overlap) {
    step::enter_if(overlap);
    unsigned b = blockIdx.x;
    if constexpr (Fused) {
        if (b < a.arrival_blocks) {
            const unsigned i = b * kPrologueThreads + threadIdx.x;
            if (i < a.arrival_count) a.arrivals[i] = 0U;
            return;
        }
        b -= a.arrival_blocks;
    }
    if (b < a.map_blocks) return small_m_map(a.map, b * kPrologueThreads + threadIdx.x);
    b -= a.map_blocks;
    if constexpr (Mx) {
        if (b < a.expert_blocks)
            return small_m_mx_experts(a.matrices, a.map.experts, a.mx_gate, a.mx_down, b * kPrologueThreads + threadIdx.x);
        b -= a.expert_blocks;
        mx8::quantize_rows_block<float>(a.mx, b % a.mx_x, b / a.mx_x);
    } else {
        if (b < a.nv_blocks) return sm120::quantize_rows_block<float, Mse>(a.nv, b);
        b -= a.nv_blocks;
        if (b < a.descriptor_blocks) return sm120::plan_descriptor(a.gate, b * kPrologueThreads + threadIdx.x);
        b -= a.descriptor_blocks;
        sm120::plan_descriptor(a.down, b * kPrologueThreads + threadIdx.x);
    }
}

template <class F>
cudaError_t with_policy(sm120::SmallMTile tile, F&& f) {
    if (tile == sm120::small_m_tile_of<sm120::SmallM16N32>()) return f.template operator()<sm120::SmallM16N32>();
    if (tile == sm120::small_m_tile_of<sm120::SmallM16N64>()) return f.template operator()<sm120::SmallM16N64>();
    if (tile == sm120::small_m_tile_of<sm120::SmallM64N64>()) return f.template operator()<sm120::SmallM64N64>();
    return f.template operator()<sm120::SmallM128N64>();
}

struct SmallMView {
    small::Layout l;
    unsigned* plan;
    unsigned* sorted;
    unsigned* token_of;
    std::uint32_t* combine;
    float* weights;
    contract::TileRows* gate_tiles;
    contract::TileRows* down_tiles;
    unsigned* tile_count;
    mx8::Expert* mx_gate;
    mx8::Expert* mx_down;
    float* fp32;
    std::uint16_t* bf16;
    std::uint8_t* image;
    std::uint8_t* token_image;
    unsigned* arrivals;
};
SmallMView view(const SmallMArgs& a, bool fused = false) {
    const auto l = small::layout(a.rows, a.top_k, a.experts, a.hidden, a.intermediate, fused);
    auto* b = a.arena;
    return {l, reinterpret_cast<unsigned*>(b + l.plan_words), reinterpret_cast<unsigned*>(b + l.sorted),
            reinterpret_cast<unsigned*>(b + l.token_of), reinterpret_cast<std::uint32_t*>(b + l.combine_rows),
            reinterpret_cast<float*>(b + l.weights), reinterpret_cast<contract::TileRows*>(b + l.gate_tiles),
            reinterpret_cast<contract::TileRows*>(b + l.down_tiles), reinterpret_cast<unsigned*>(b + l.tile_count),
            reinterpret_cast<mx8::Expert*>(b + l.mx_experts),
            reinterpret_cast<mx8::Expert*>(b + l.mx_experts + small::kMxExpertBytes * a.experts),
            reinterpret_cast<float*>(b + l.fp32), reinterpret_cast<std::uint16_t*>(b + l.bf16), b + l.image,
            b + l.token_image, fused ? reinterpret_cast<unsigned*>(b + l.arrivals) : nullptr};
}
bool admitted(const SmallMArgs& a) {
    return a.ids && a.csr_combine_rows && a.csr_weights && a.matrices && a.arena && a.input && a.rows != 0U &&
           a.rows <= small::kMaxRows && a.top_k != 0U && a.experts != 0U &&
           reinterpret_cast<std::uintptr_t>(a.arena) % 256U == 0U && a.hidden % 128U == 0U && a.intermediate % 128U == 0U &&
           (a.mxfp8 || a.token_image);
}
// Sorted rows image of the MXFP8 inner activations: codes padded x I, scales padded x I / 32 after them.
std::uint8_t* mx_scales(std::uint8_t* image, std::size_t rows, unsigned width) {
    return image + small::align256(rows * width);
}

// The split MXFP8 gate-up stores the down projection's activation image itself (SwiGLU, then the per-32 UE8M0 quantizer from
// registers) when its tile owns whole MX blocks (64 outputs: grouped_mxfp8_layout.hpp gate_quantize_tile) and the
// configuration's activation is the softcapped SwiGLU. small_m_gate and small_m_down share this rule: the gate stores the
// image, the down skips quantize_rows. Same codes and scales as the activation launch + quantize_rows, in the same sorted-row
// image. STRIX_CUDA_MOE_MXFP8_GATE_QUANTIZE=1 enables this epilogue for a same-build A/B.
bool mx_gate_quantizes(const SmallMArgs& a, unsigned plan_tile) {
    static const bool enabled = ::strix::env_flag_default_off(kMxfp8GateQuantizeEnv);
    return enabled && a.mxfp8 && mx8::gate_quantize_tile(mx8::select_small_m_tile(plan_tile, a.hidden)) &&
           a.intermediate % mx8::kBlock == 0U &&
           ::strix::moe_core::expert_activation::fits_form(::strix::moe_core::expert_activation::Form::softcapped_swiglu,
                                                           a.gate_cap, a.up_cap);
}

cudaError_t prepare_small_m(const SmallMArgs& a, const SmallMView& v, unsigned arrival_count, cudaStream_t stream) {
    const auto& p = v.l.plan;
    const unsigned padded = p.rows, max_ctas = p.max_ctas, tile = p.tile;
    const unsigned gate_width = 2U * a.intermediate;
    auto status = ::strix::cuda::core::expert_tile_plan::build(reinterpret_cast<const int*>(a.ids), a.rows, a.top_k, a.experts,
                                                               p, v.plan, v.sorted, stream);
    if (status != cudaSuccess) return status;
    // Row base of the descriptors = the sorted BF16 activation rows (an index base for the projection; read only by down).
    const auto* row_base = v.bf16;
    SmallMPrologue pro{};
    pro.map = SmallMMap{a.ids, a.top_k, a.experts, padded, v.sorted, a.csr_combine_rows, a.csr_weights, v.token_of,
                        v.combine, v.weights, a.failure};
    pro.map_blocks = sm120::cdiv(padded, kPrologueThreads);
    pro.arrivals = v.arrivals;
    pro.arrival_count = arrival_count;
    pro.arrival_blocks = sm120::cdiv(arrival_count, kPrologueThreads);
    unsigned blocks = pro.map_blocks + pro.arrival_blocks;
    if (a.mxfp8) {
        if (a.hidden % mx8::kBlock != 0U) return cudaErrorInvalidValue;
        pro.matrices = a.matrices;
        pro.mx_gate = v.mx_gate;
        pro.mx_down = v.mx_down;
        pro.expert_blocks = sm120::cdiv(a.experts, kPrologueThreads);
        pro.mx = mx8::QuantizeArgs<float>{a.input, a.hidden, nullptr, a.rows, a.hidden, v.token_image,
                                          mx_scales(v.token_image, a.rows, a.hidden)};
        pro.mx_x = sm120::cdiv(a.hidden / mx8::kBlock, 8U);
        blocks += pro.expert_blocks + pro.mx_x * a.rows;
    } else {
        const auto image = contract::make_image(a.token_image, a.rows, a.hidden);
        pro.nv = contract::QuantizeArgs<float>{a.input, a.hidden, nullptr, a.rows, a.hidden, image, a.failure};
        if (!quantize_admitted(pro.nv)) return cudaErrorInvalidValue;
        pro.nv_blocks = sm120::cdiv(a.rows, 8U);
        pro.gate = sm120::PlanDescriptorArgs{v.plan, max_ctas, tile, a.matrices, row_base, v.fp32, a.hidden, gate_width,
                                             v.gate_tiles, v.tile_count, 2U, a.failure};
        pro.down = sm120::PlanDescriptorArgs{v.plan, max_ctas, tile, a.matrices + 1, v.bf16, v.fp32, a.intermediate,
                                             a.hidden, v.down_tiles, v.tile_count + 1, 2U, a.failure};
        pro.descriptor_blocks = sm120::cdiv(max_ctas, kPrologueThreads);
        blocks += pro.nv_blocks + 2U * pro.descriptor_blocks;
    }
    const auto submit = [&]<bool Fused>() {
        const auto kernel = a.mxfp8 ? small_m_prologue<true, false, Fused>
                                    : (a.rule == contract::ScaleRule::mse ? small_m_prologue<false, true, Fused>
                                                                          : small_m_prologue<false, false, Fused>);
        return step::launch_step(kernel, blocks, kPrologueThreads, 0, stream, pro);
    };
    return arrival_count != 0U ? submit.template operator()<true>() : submit.template operator()<false>();
}
}  // namespace

cudaError_t small_m_gate(const SmallMArgs& a, bool* fused, cudaStream_t stream) {
    if (!admitted(a) || !fused) return cudaErrorInvalidValue;
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    *fused = false;
    const auto v = view(a);
    const auto& p = v.l.plan;
    const unsigned max_ctas = p.max_ctas, tile = p.tile;
    const unsigned gate_width = 2U * a.intermediate;
    if (const auto e = prepare_small_m(a, v, 0U, stream); e != cudaSuccess) return e;
    if (a.mxfp8) {
        const mx8::Args gate{v.plan, v.mx_gate, v.token_image, mx_scales(v.token_image, a.rows, a.hidden), v.token_of,
                             nullptr, v.fp32, gate_width, a.hidden, gate_width};
        if (mx_gate_quantizes(a, tile)) {
            // Rows of the image = sorted rows (padded plan rows), as quantize_rows over the BF16 activation rows writes them.
            const mx8::FusedGateArgs quantized{gate, {v.image, mx_scales(v.image, p.rows, a.intermediate), a.failure,
                                                      a.gate_cap, a.up_cap}};
            *fused = true;
            return with_policy(sm120::select_small_m_tile(tile, a.hidden), [&]<class P>() {
                if constexpr (P::kBN == mx8::kGateQuantizeOutputs)
                    return mx8::launch_small_m<P>(quantized, max_ctas, tile, stream);
                else return cudaErrorInvalidValue;
            });
        }
        return with_policy(sm120::select_small_m_tile(tile, a.hidden), [&]<class P>() {
            return mx8::launch_small_m<P>(gate, max_ctas, tile, stream);
        });
    }
    contract::Args args{{v.gate_tiles, max_ctas, a.hidden, gate_width, v.tile_count, a.failure, tile},
                         v.bf16, contract::make_image(a.token_image, a.rows, a.hidden)};
    args.row_index = v.token_of;
    args.adaptive_decode_rows = true;
    const auto selected = sm120::select_small_m_tile(tile, a.hidden);
    const bool activate = selected.outputs >= 64U && std::isfinite(a.gate_cap) && a.gate_cap > 0.0F &&
                          std::isfinite(a.up_cap) && a.up_cap > 0.0F;
    if (activate) {
        args.tiles.gate_cap = a.gate_cap;
        args.tiles.up_cap = a.up_cap;
        args.tiles.rebase_to = v.bf16;
        args.store_bf16_activation = true;
        *fused = true;
        return with_policy(selected, [&]<class P>() {
            if constexpr (P::kBN >= 64U) return sm120::launch_small_m<P, false, true>(args, max_ctas, tile, stream, small_m_evict_first());
            else return cudaErrorInvalidValue;
        });
    }
    return with_policy(selected, [&]<class P>() { return sm120::launch_small_m<P>(args, max_ctas, tile, stream, small_m_evict_first()); });
}

cudaError_t small_m_down(const SmallMArgs& a, cudaStream_t stream) {
    if (!admitted(a)) return cudaErrorInvalidValue;
    const auto v = view(a);
    const auto& p = v.l.plan;
    const unsigned padded = p.rows, max_ctas = p.max_ctas, tile = p.tile;
    const auto selected = sm120::select_small_m_tile(tile, a.intermediate);
    if (a.mxfp8) {
        // The gate-up already stored the image (mx_gate_quantizes): no quantizer launch.
        if (!mx_gate_quantizes(a, tile)) {
            const auto status = mx8::quantize(
                mx8::QuantizeArgs<std::uint16_t>{v.bf16, a.intermediate, nullptr, padded, a.intermediate, v.image,
                                                 mx_scales(v.image, padded, a.intermediate)},
                stream);
            if (status != cudaSuccess) return status;
        }
        const mx8::Args down{v.plan, v.mx_down, v.image, mx_scales(v.image, padded, a.intermediate), nullptr, nullptr,
                             v.fp32, a.hidden, a.intermediate, a.hidden};
        return with_policy(selected, [&]<class P>() { return mx8::launch_small_m<P>(down, max_ctas, tile, stream); });
    }
    const auto image = contract::make_image(v.image, padded, a.intermediate);
    // The combine table is the existing bijection from live token/expert
    // assignments to sorted rows. Both the BF16 input and the quantized
    // image retain their padded offsets. Tile descriptors bound all reads.
    static const bool compact = envcfg::flag("STRIX_CUDA_NVFP4_SKIP_PADDING", false, EnvFlagMatch::exact);
    contract::QuantizeArgs<std::uint16_t> quant{v.bf16, a.intermediate, nullptr, padded, a.intermediate, image, a.failure};
    cudaError_t status;
    if (compact && a.rows * a.top_k < padded) {
        quant.rows = a.rows * a.top_k;
        quant.index = v.combine;
        if (!quantize_admitted(quant)) return cudaErrorInvalidValue;
        if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
        const auto kernel = a.rule == contract::ScaleRule::mse ? sm120::quantize_rows<std::uint16_t, true, 1U, true>
                                                                : sm120::quantize_rows<std::uint16_t, false, 1U, true>;
        status = step::launch_step(kernel, (quant.rows + 7U) / 8U, 256, 0, stream, quant);
    } else {
        status = quantize_rows(quant, stream, a.rule);
    }
    if (status != cudaSuccess) return status;
    // The down descriptors were written by small_m_gate's prologue (small_m_gate precedes small_m_down on the stream).
    contract::Args args{{v.down_tiles, max_ctas, a.intermediate, a.hidden, v.tile_count + 1, a.failure, tile}, v.bf16, image};
    args.adaptive_decode_rows = true;
    return with_policy(selected, [&]<class P>() { return sm120::launch_small_m<P>(args, max_ctas, tile, stream, small_m_evict_first()); });
}

cudaError_t small_m_fused(const SmallMArgs& a, float* output, cudaStream_t stream) {
    // Every refusal precedes the first enqueue. The dispatch admits the form with the same shared rule
    // (expert_small_m::fused_decline) and runs the split body for a declined one, so a refusal here is invalid input.
    // After prepare_small_m a failing launch is a step error: the caller discards the step (no fallback over a
    // partially written arena).
    if (!admitted(a) || !output || a.hidden == 0U || a.intermediate == 0U ||
        small::fused_decline({true, true, a.mxfp8, a.gate_cap, a.up_cap, a.rule, true}) != small::FusedDecline::none)
        return cudaErrorInvalidValue;
    const float row_scale = small::fused_row_scale(a.gate_cap, a.up_cap);
    if (const auto e = arch::native_nvfp4_status(); e != cudaSuccess) return e;
    const auto v = view(a, true);
    const auto& p = v.l.plan;
    const unsigned tile = p.tile, max_ctas = p.max_ctas, gate_width = 2U * a.intermediate;
    // Gate and up must share a 64-output tile even when K normally picks the narrow 32-output policy.
    const auto gate_policy = sm120::select_small_m_tile(tile, sm120::kSmallMNarrowK + 1U);
    const auto down_policy = sm120::select_small_m_tile(tile, a.intermediate);
    if (gate_policy.outputs != 64U || down_policy.outputs < small::kMinDownOutputs || a.hidden % down_policy.outputs != 0U ||
        gate_width % gate_policy.outputs != 0U)
        return cudaErrorInvalidValue;
    const unsigned arrivals = a.rows * (a.hidden / down_policy.outputs);
    if (const auto e = prepare_small_m(a, v, arrivals, stream); e != cudaSuccess) return e;
    const expert_fused::DownTail combine{{v.fp32, a.hidden, v.combine, v.weights, a.rows, a.top_k, a.hidden,
                                          output, a.hidden, a.failure}, v.token_of, v.arrivals};
    if (a.mxfp8) {
        auto* const scales = mx_scales(v.image, p.rows, a.intermediate);
        const mx8::FusedGateArgs gate{{v.plan, v.mx_gate, v.token_image,
                                     mx_scales(v.token_image, a.rows, a.hidden), v.token_of,
                                     nullptr, nullptr, gate_width, a.hidden, gate_width},
                                    {v.image, scales, a.failure, a.gate_cap, a.up_cap}};
        const auto status = with_policy(gate_policy, [&]<class P>() {
            if constexpr (P::kBN == 64U) return mx8::launch_small_m<P>(gate, max_ctas, tile, stream);
            else return cudaErrorInvalidValue;
        });
        if (status != cudaSuccess) return status;
        const mx8::FusedDownArgs down{{v.plan, v.mx_down, v.image, scales, nullptr, nullptr,
                                      v.fp32, a.hidden, a.intermediate, a.hidden}, combine};
        return with_policy(down_policy, [&]<class P>() { return mx8::launch_small_m<P>(down, max_ctas, tile, stream); });
    }

    const auto token_image = contract::make_image(a.token_image, a.rows, a.hidden);
    const auto down_image = contract::make_image(v.image, p.rows, a.intermediate);
    sm120::FusedGateArgs gate{{{v.gate_tiles, max_ctas, a.hidden, gate_width, v.tile_count, a.failure, tile},
                               v.bf16, token_image}, {down_image, row_scale}};
    gate.row_index = v.token_of;
    gate.adaptive_decode_rows = true;
    gate.tiles.gate_cap = a.gate_cap;
    gate.tiles.up_cap = a.up_cap;
    const auto status = with_policy(gate_policy, [&]<class P>() {
        if constexpr (P::kBN == 64U) return sm120::launch_small_m<P, false, true>(gate, max_ctas, tile, stream, small_m_evict_first());
        else return cudaErrorInvalidValue;
    });
    if (status != cudaSuccess) return status;
    sm120::FusedDownArgs down{{{v.down_tiles, max_ctas, a.intermediate, a.hidden, v.tile_count + 1, a.failure, tile},
                               v.bf16, down_image}, combine};
    down.adaptive_decode_rows = true;
    return with_policy(down_policy, [&]<class P>() { return sm120::launch_small_m<P>(down, max_ctas, tile, stream, small_m_evict_first()); });
}

}  // namespace strix::cuda::core::grouped_w4a4
