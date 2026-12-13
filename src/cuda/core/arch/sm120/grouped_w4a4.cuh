#pragma once
// sm_120 body of the grouped W4A4 expert projection (contract and identity: moe_core/grouped_w4a4.hpp; stage layout and
// coordinate maps: grouped_w4a4_layout.hpp). The activation quantiser is the family rule of nvfp4_tile.cuh (encode_values),
// stored canonically.
#include <cuda_runtime.h>

#include <type_traits>

#include "moe_core/expert_activation.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "grouped_w4a4_layout.hpp"
#include "expert_fused.cuh"
#include "strix/cuda/core/nvfp4_tile.hpp"
#include "nvfp4_mma.cuh"
#include "nvfp4_quant.cuh"
#include "../../ptx.cuh"
#include "../../resident_tail.cuh"

namespace strix::cuda::core::grouped_w4a4::sm120 {

namespace contract = ::strix::moe_core::grouped_w4a4;
namespace packed = ::strix::weight::microscaled;
namespace quant = ::strix::cuda::core::nvfp4::tile::sm120;
static_assert(contract::kRowScaleDiv == ::strix::cuda::core::nvfp4::tile::kRowScaleDiv, "one activation quantiser rule");
static_assert(contract::kTileRows == kRows && contract::kTileOutputs == kOutputs && contract::kInputBlock == kStageInputs);

// One warp per destination row, 8 rows per CTA. Row amax over 16-byte vectors (exact in any order), ts = amax / 2688,
// then group q -> encode_values (Mse: encode_values_mse, scale rule mse@1 of moe_core/nvfp4_act_rule.hpp) -> 8 code bytes at
// 8 q and scale byte q (canonical row-major). A bool, not the rule enum: the host stub of an enum-alias kernel parameter does
// not compile. Terms 2 (two-term rule r2@1, moe_core/nvfp4_act_rule.hpp): the group's residual after term 1 is encoded with the
// same rule and row scale into code bytes width / 2 + 8 q and scale byte width / 16 + q.
// The body is one warp of 256-thread block `block` (8 rows per block); the small-M prologue
// (grouped_w4a4.cu small_m_prologue) runs the same body from a block range of its own grid.
template <class T, bool Mse = false, unsigned Terms = 1U, bool Scatter = false>
__device__ __forceinline__ void quantize_rows_block(const contract::QuantizeArgs<T>& a, unsigned block) {
    if (a.failure && *a.failure != 0U) return;
    const unsigned lane = threadIdx.x & 31U, row = block * 8U + (threadIdx.x >> 5U);
    if (row >= a.rows) return;
    const std::size_t source_row = a.index ? a.index[row] : row;
    // A compact launch can address the same sorted row in both images.
    const std::size_t dst = Scatter ? source_row : row;
    const T* src = a.source + source_row * a.source_row;
    constexpr unsigned kPerVec = 16U / sizeof(T);
    float amax = 0.f;
    for (unsigned i = lane; i < a.width / kPerVec; i += 32U) amax = fmaxf(amax, quant::abs_max16(src, i));
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const float ts = __fdiv_rn(amax, contract::kRowScaleDiv);
    std::uint8_t* codes = a.output.codes + dst * a.output.code_row;
    std::uint8_t* scales = a.output.scales + dst * a.output.scale_row;
    if (lane == 0U) a.output.row_scale[dst] = ts;
    for (unsigned q = lane; q < a.width / contract::kGroup; q += 32U) {
        float v[16];
        quant::load_row_group(src, q, v);
        std::uint32_t word[2];
        if constexpr (Terms == 1U) {
            if constexpr (Mse) scales[q] = quant::encode_values_mse(v, ts, word);
            else scales[q] = quant::encode_values(v, ts, word);
            *reinterpret_cast<uint2*>(codes + 8U * q) = make_uint2(word[0], word[1]);
        } else {
            static_assert(Terms == 2U, "one or two terms");
            const std::uint8_t code = Mse ? quant::encode_values_mse(v, ts, word) : quant::encode_values(v, ts, word);
            scales[q] = code;
            *reinterpret_cast<uint2*>(codes + 8U * q) = make_uint2(word[0], word[1]);
            float r[16];
            ::strix::moe_core::nvfp4_act::residual(v, __fmul_rn(::strix::moe_core::nvfp4_act::e4m3_value(code), ts), word, r);
            const unsigned half = a.width / contract::kGroup;
            scales[half + q] = Mse ? quant::encode_values_mse(r, ts, word) : quant::encode_values(r, ts, word);
            *reinterpret_cast<uint2*>(codes + 8U * (half + q)) = make_uint2(word[0], word[1]);
        }
    }
}

template <class T, bool Mse = false, unsigned Terms = 1U, bool Scatter = false>
__global__ void __launch_bounds__(256) quantize_rows(const contract::QuantizeArgs<T> a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    quantize_rows_block<T, Mse, Terms, Scatter>(a, blockIdx.x);
}

__device__ __forceinline__ std::uint16_t bf16_bits(float value) {
    std::uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ std::uint16_t e4m3_pair(float lo, float hi) {
    std::uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(lo), "f"(hi));
    return bits;
}

// One warp per contiguous E4M3 block. Store canonical row-major code and
// scale planes. The gate-up input is shared by every assignment of a token.
static __global__ void quantize_mxfp8(const contract::QuantizeArgs<float> a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    if (a.failure && *a.failure != 0U) return;
    namespace mx = ::strix::core::mxfp8_quant;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned block = blockIdx.x * 8U + threadIdx.x / 32U;
    const unsigned row = blockIdx.y;
    if (block >= a.width / mx::kBlock) return;
    const unsigned col = block * mx::kBlock + lane;
    const unsigned input_row = a.index ? a.index[row] : row;
    const float value = a.source[std::size_t{input_row} * a.source_row + col];
    float amax = fabsf(value);
#pragma unroll
    for (unsigned d = 16U; d != 0U; d >>= 1U)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, d));
    const auto scale = mx::block_scale(amax);
    a.output.codes[std::size_t{row} * a.output.code_row + col] =
        static_cast<std::uint8_t>(e4m3_pair(mx::normalize(value, scale), 0.F));
    if (lane == 0U) a.output.scales[std::size_t{row} * a.output.scale_row + block] = scale;
}

__device__ __forceinline__ void mma_mxfp8(float (&c)[4], const unsigned (&a)[4],
                                         const unsigned* b, unsigned sa, unsigned sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                 ".f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
    __trap();
#endif
}

// One warp computes [gate 32 | up 32] for each of its 32 rows. For a
// fixed token (lane % 4, z % 2), eight lanes own its 32 channels. Reduce
// those lanes' maxima after applying the shared BF16 SwiGLU rule.
template <unsigned Outputs, unsigned Rows, unsigned Fragments>
__device__ __forceinline__ void store_mxfp8_activation(const contract::Args& a, const float (&acc)[4][Fragments][4],
                                                       std::size_t first, unsigned rows, unsigned live,
                                                       unsigned first_output, unsigned warp, unsigned lane) {
    namespace mx = ::strix::core::mxfp8_quant;
    namespace act = ::strix::moe_core::expert_activation::detail;
    namespace scalars = ::strix::weight::scalar_float;
    const ::strix::moe::SoftcappedSwiglu<act::DeviceMath> activation{a.tiles.gate_cap, a.tiles.up_cap};
    const unsigned first_col = (first_output + warp_outputs<Outputs>(warp)) / 2U;
#pragma unroll
    for (unsigned nt = 0U; nt < Fragments; ++nt) {
        if (nt >= live) continue;
#pragma unroll
        for (unsigned z = 0U; z < 2U; ++z) {
            float v[2][2];
            float amax = 0.F;
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt) {
#pragma unroll
                for (unsigned half = 0U; half < 2U; ++half) {
                    const unsigned j = z + 2U * half;
                    const auto bits = act::activate_bf16(activation, acc[mt][nt][j], acc[mt + 2U][nt][j]);
                    v[mt][half] = scalars::u2f(std::uint32_t{bits} << 16U);
                    amax = fmaxf(amax, fabsf(v[mt][half]));
                }
            }
#pragma unroll
            for (unsigned d = 4U; d <= 16U; d <<= 1U)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, d));
            const unsigned row = acc_row<Outputs, Rows>(warp, nt, lane, z);
            if (row >= rows) continue;
            const auto scale = mx::block_scale(amax);
            const std::size_t assignment = first + row;
            auto* dst = a.activated.codes + assignment * a.activated.code_row + first_col + lane / 4U;
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt) {
                const auto bits = e4m3_pair(mx::normalize(v[mt][0], scale), mx::normalize(v[mt][1], scale));
                dst[16U * mt] = static_cast<std::uint8_t>(bits);
                dst[16U * mt + 8U] = static_cast<std::uint8_t>(bits >> 8U);
            }
            if (lane < 4U)
                a.activated.scales[assignment * a.activated.scale_row + first_col / mx::kBlock] = scale;
        }
    }
}

// The paired gate and up channels are in the same warp. Preserve the two
// pre-activation BF16 roundings and write only the compact activation row.
template <unsigned Outputs, unsigned Rows, unsigned Fragments>
__device__ __forceinline__ void store_nvfp4_activation(const contract::Args& a, const float (&acc)[4][Fragments][4],
                                                       std::size_t first, unsigned rows, unsigned live,
                                                       unsigned first_output, unsigned warp, unsigned lane, float outer) {
    namespace act = ::strix::moe_core::expert_activation::detail;
    const ::strix::moe::SoftcappedSwiglu<act::DeviceMath> activation{a.tiles.gate_cap, a.tiles.up_cap};
    const unsigned first_col = (first_output + warp_outputs<Outputs>(warp)) / 2U;
    const unsigned width = a.tiles.outputs / 2U;
#pragma unroll
    for (unsigned nt = 0U; nt < Fragments; ++nt) {
        if (nt >= live) continue;
#pragma unroll
        for (unsigned z = 0U; z < 4U; ++z) {
            const unsigned row = acc_row<Outputs, Rows>(warp, nt, lane, z);
            if (row >= rows) continue;
            const auto assignment = first + row;
            const auto image_row = a.row_index ? a.row_index[assignment] : assignment;
            const auto scale = __fmul_rn(outer, a.input.row_scale[image_row]);
            auto* dst = a.tiles.rebase_to + assignment * width + first_col + lane / 4U + 8U * (z >> 1U);
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt)
                dst[16U * mt] = act::activate_bf16(activation, __fmul_rn(acc[mt][nt][z], scale),
                                                  __fmul_rn(acc[mt + 2U][nt][z], scale));
        }
    }
}

struct GateQuantize {
    contract::Image image;
    float row_scale;
};
using FusedGateArgs = expert_fused::ProjectionArgs<contract::Args, GateQuantize>;
using FusedDownArgs = expert_fused::ProjectionArgs<contract::Args, expert_fused::DownTail>;

// Materialize only a CTA-local BF16 tile, overlaying the drained cp.async
// ring. Each 16-channel group keeps the canonical nearest NVFP4 encoder.
// The activation cap supplies a common outer scale across all output CTAs.
template <unsigned Rows, unsigned Fragments>
__device__ __forceinline__ void store_quantized_gate(const FusedGateArgs& a,
                                                    const float (&acc)[4][Fragments][4],
                                                    std::size_t first, unsigned rows, unsigned live,
                                                    unsigned first_output, unsigned warp, unsigned lane,
                                                    float outer, std::uint8_t* smem) {
    namespace act = ::strix::moe_core::expert_activation::detail;
    const ::strix::moe::SoftcappedSwiglu<act::DeviceMath> activation{a.tiles.gate_cap, a.tiles.up_cap};
    auto* const local = reinterpret_cast<std::uint16_t*>(smem);
    __syncthreads();
#pragma unroll
    for (unsigned nt = 0U; nt < Fragments; ++nt) {
        if (nt >= live) continue;
#pragma unroll
        for (unsigned z = 0U; z < 4U; ++z) {
            const unsigned row = acc_row<64U, Rows>(warp, nt, lane, z);
            if (row >= rows) continue;
            const float m = __fmul_rn(outer, a.input.row_scale[a.row_index[first + row]]);
            const unsigned col = lane / 4U + 8U * (z >> 1U);
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt)
                local[row * 32U + col + 16U * mt] =
                    act::activate_bf16(activation, __fmul_rn(acc[mt][nt][z], m), __fmul_rn(acc[mt + 2U][nt][z], m));
        }
    }
    __syncthreads();

    const auto image = a.tail.image;
    const float row_scale = a.tail.row_scale;
    for (unsigned i = threadIdx.x; i < rows * 2U; i += blockDim.x) {
        const unsigned row = i / 2U, group = i % 2U;
        const std::size_t assignment = first + row;
        const unsigned dst = first_output / 32U + group;
        float values[16];
        quant::load_row_group(local + row * 32U, group, values);
        std::uint32_t words[2];
        image.scales[assignment * image.scale_row + dst] = quant::encode_values(values, row_scale, words);
        *reinterpret_cast<uint2*>(image.codes + assignment * image.code_row + 8U * dst) =
            make_uint2(words[0], words[1]);
        if (dst == 0U) image.row_scale[assignment] = row_scale;
    }
}

// Grid (outputs / Outputs, row slices, tile count). Slice y covers up to Rows
// rows starting at Rows * y. Stage s (128 inputs) of weight row o: codes + 64 s, scales + 8 s of physical
// row o; activation row r < slice rows, term t: image row first + r at codes + t K / 2 + 64 s, scales + t K / 16 + 8 s; rows in
// a partly live n8 block are zero-filled (zero codes and scales, product 0, never stored); activation code rows are copied up to a
// multiple of 16 (zero past the live rows: the x4 B fragment load reads n8 blocks in pairs), scale rows up to a multiple of 8 (only
// live n8 blocks read scale words); rows past those are neither copied nor read. Terms 2 (image rows [q1 | q2], one row scale): ONE K sweep; a stage holds the weight block once
// and both terms' activation blocks, and each weight fragment feeds the term 1 and then the term 2 MMA of its 64-input block
// (one FP32 chain per accumulator: block 0 q1, block 0 q2, block 1 q1, ...); same epilogue.
template <unsigned Terms = 1U, unsigned Outputs = kOutputs, unsigned Rows = kRows,
          unsigned Stages = stage_count(Terms), bool MxFp8 = false, bool Activate = false,
          bool EvictFirst = false, unsigned Panels = 1U, bool Bf16Out = false,
          class ProjArgs = contract::Args>
__global__ void __launch_bounds__((transfer_threads<Outputs, Rows, Panels>), 1) projection(const ProjArgs a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    static_assert(Terms == 1U || Terms == 2U, "one or two terms");
    static_assert(!MxFp8 || Terms == 1U);
    static_assert(!Activate || (Terms == 1U && Outputs >= 64U));
    static_assert(Panels == 1U || (Panels == 2U && Terms == 1U && !MxFp8));
    static_assert(!Bf16Out || (!MxFp8 && !Activate), "BF16 store: the NVFP4 projection epilogue");
    constexpr auto kInputsPerStage = MxFp8 ? contract::kMxStageInputs : kStageInputs;
    constexpr auto kScaleGroup = MxFp8 ? contract::kMxGroup : contract::kGroup;
    using Layout = TileLayout<Outputs, Rows>;
    constexpr unsigned kThreadsT = transfer_threads<Outputs, Rows, Panels>;
    constexpr unsigned kPanelBytes = Layout::stage_size(Terms), kStageBytesT = Panels * kPanelBytes, kStagesT = Stages;
    constexpr unsigned kStageRows = Outputs + Terms * Rows;
    constexpr unsigned kCodeChunksT = (4U * kStageRows + kThreadsT - 1U) / kThreadsT;
    constexpr unsigned kScaleChunksT = (kStageRows + kThreadsT - 1U) / kThreadsT;
    constexpr unsigned kN = Layout::row_fragments, kM = Layout::column_fragments;
    const auto& args = a.tiles;
    if ((args.failure && *args.failure != 0U) || (args.tile_count && blockIdx.z >= *args.tile_count)) return;
    contract::TileRows tile = args.tiles[blockIdx.z];
    const unsigned first_row = blockIdx.y * Rows;
    if (first_row >= tile.rows) return;
    tile.input += std::size_t{first_row} * tile.input_row;
    tile.output += std::size_t{first_row} * tile.output_row;
    tile.rows -= first_row;
    const unsigned rows = tile.rows < Rows ? tile.rows : Rows, rows8 = scale_copy_rows(rows), rows16 = code_copy_rows(rows);
    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned first_output = blockIdx.x * Outputs;
    const std::size_t first = static_cast<std::size_t>(tile.input - a.row_base) / tile.input_row;
    const std::size_t w_code_row = MxFp8 ? args.inputs : args.inputs / 2U;
    const std::size_t w_scale_row = args.inputs / kScaleGroup;
    const auto weight_row = [&](unsigned row) {
        unsigned logical = first_output + row;
        if constexpr (Activate) logical = (logical / 64U) * 32U + logical % 32U + (row % 64U >= 32U ? args.outputs / 2U : 0U);
        return packed::physical_row(tile.weights.row_order, tile.weights.rows, logical);
    };
    // Image row of tile row r (Args::row_index: token image, read once per copy source and once per stored row).
    const auto image_row = [&](unsigned r) -> std::size_t { return a.row_index ? a.row_index[first + r] : first + r; };

    // Per-thread copy sources, resolved once; a stage advances codes by 64 B and scales by 8 B. Term t of an image row starts at
    // code byte t K / 2 and scale byte t K / 16 (the weight row strides).
    const std::uint8_t* code_src[kCodeChunksT];
    std::uint32_t code_dst[kCodeChunksT];
    bool code_ok[kCodeChunksT], code_issue[kCodeChunksT];
#pragma unroll
    for (unsigned j = 0; j < kCodeChunksT; ++j) {
        code_issue[j] = thread + kThreadsT * j < 4U * kStageRows;
        if (!code_issue[j]) continue;
        const Chunk c = code_chunk<Outputs, Rows, kThreadsT>(thread, j);
        if (c.activation) {
            const unsigned r = c.row % Rows, term = c.row / Rows;
            code_ok[j] = r < rows;
            code_issue[j] = r < rows16;
            code_src[j] = a.input.codes + image_row(code_ok[j] ? r : 0U) * a.input.code_row + term * w_code_row + 16U * c.part;
        } else {
            const auto row = weight_row(c.row);
            code_ok[j] = code_issue[j] = true;
            code_src[j] = tile.weights.codes + row * w_code_row + 16U * c.part;
        }
        code_dst[j] = base + stage_offset<Outputs>(c.activation, c.row, 16U * c.part);
    }
    const std::uint8_t* scale_src[kScaleChunksT];
    std::uint32_t scale_dst[kScaleChunksT];
    bool scale_ok[kScaleChunksT], scale_issue[kScaleChunksT];
#pragma unroll
    for (unsigned j = 0; j < kScaleChunksT; ++j) {
        scale_ok[j] = scale_issue[j] = thread + kThreadsT * j < kStageRows;
        if (!scale_issue[j]) continue;
        const Chunk sc = scale_chunk<Outputs, Rows, kThreadsT>(thread, j);
        if (sc.activation) {
            const unsigned r = sc.row % Rows, term = sc.row / Rows;
            scale_ok[j] = scale_ok[j] && r < rows;
            scale_issue[j] = scale_issue[j] && r < rows8;
            scale_src[j] = a.input.scales + image_row(r < rows ? r : 0U) * a.input.scale_row + term * w_scale_row;
        } else {
            const auto row = weight_row(sc.row);
            scale_src[j] = tile.weights.block_scales + row * w_scale_row;
        }
        scale_dst[j] = base + stage_offset<Outputs>(sc.activation, sc.row, kScaleOffset);
    }
    // Keep the pipeline asynchronous for the actual weight loads, including
    // scales. Activation copies retain their ordinary cache and zero-fill policy.
    const bool stream_weights = EvictFirst || (overlap && !a.adaptive_decode_rows);
    const std::uint64_t weight_policy = stream_weights ? ptx::cp_async_streaming_policy() : 0U;
    const auto load_panel = [&](unsigned stage, unsigned offset) {
#pragma unroll
        for (unsigned j = 0; j < kCodeChunksT; ++j) {
            if (!code_issue[j]) continue;
            const auto dst = code_dst[j] + offset;
            const auto* src = code_src[j] + std::size_t{kCodeBytes} * stage;
            const bool weight = !code_chunk<Outputs, Rows, kThreadsT>(thread, j).activation;
            if (stream_weights && weight)
                ptx::cp_async16_streaming(dst, src, weight_policy);
            else
                ptx::cp_async16_zfill(dst, src, code_ok[j]);
        }
#pragma unroll
        for (unsigned j = 0; j < kScaleChunksT; ++j) {
            if (!scale_issue[j]) continue;
            const auto dst = scale_dst[j] + offset;
            // Both MXFP8 K64 stages in a pair read the same aligned four
            // UE8M0 bytes. The MMA selects the two bytes for its own stage.
            const auto* src = scale_src[j] + (MxFp8 ? 4U * (stage / 2U) : std::size_t{kScaleBytes} * stage);
            if constexpr (EvictFirst) {
                if (!scale_chunk<Outputs, Rows, kThreadsT>(thread, j).activation) {
                    ptx::cp_async_small_streaming<MxFp8 ? 4U : kScaleBytes>(dst, src, weight_policy);
                    continue;
                }
            }
            if constexpr (MxFp8) ptx::cp_async4_zfill(dst, src, scale_ok[j]);
            else ptx::cp_async8_zfill(dst, src, scale_ok[j]);
        }
    };

    // Fragment offsets inside a stage (64-input block kb adds 32 B to codes, 4 B to scales; term t: stage rows + 128 t, t kXBytes).
    const unsigned live = live_blocks<Outputs, Rows>(warp, rows);
    unsigned a_off[kM], sa_off[kM], b_off[kN / 2U], sb_off[kN];
#pragma unroll
    for (unsigned mt = 0; mt < kM; ++mt) {
        a_off[mt] = stage_offset<Outputs>(false, ldsm_a_row<Outputs>(warp, mt, lane), ldsm_a_byte(0U, lane));
        sa_off[mt] = stage_offset<Outputs>(false, a_scale_row<Outputs>(warp, mt, lane), scale_byte(0U));
    }
#pragma unroll
    for (unsigned p = 0; p < kN / 2U; ++p)
        b_off[p] = stage_offset<Outputs>(true, ldsm_b_row<Outputs, Rows>(warp, p, lane), ldsm_b_byte(0U, lane));
#pragma unroll
    for (unsigned nt = 0; nt < kN; ++nt)
        sb_off[nt] = stage_offset<Outputs>(true, b_scale_row<Outputs, Rows>(warp, nt, lane), scale_byte(0U));

    const unsigned panels = args.inputs / kInputsPerStage;
    const unsigned stages = (panels + Panels - 1U) / Panels;
    const auto load = [&](unsigned stage, unsigned slot) {
#pragma unroll
        for (unsigned panel = 0U; panel < Panels; ++panel)
            if (stage * Panels + panel < panels)
                load_panel(stage * Panels + panel, slot * kStageBytesT + panel * kPanelBytes);
    };
    float acc[kM][kN][4]{};
#pragma unroll
    for (unsigned s = 0; s < kStagesT - 1U; ++s) {
        if (s < stages) load(s, s);
        ::strix::cuda::core::ptx::cp_async_commit();
    }
    for (unsigned s = 0; s < stages; ++s) {
        ::strix::cuda::core::ptx::cp_async_wait<static_cast<int>(kStagesT - 2U)>();
        __syncthreads();  // stage s visible; every warp is past stage s - 1, whose slot the next load reuses
        if (s + kStagesT - 1U < stages) load(s + kStagesT - 1U, (s + kStagesT - 1U) % kStagesT);
        ::strix::cuda::core::ptx::cp_async_commit();
        if (live == 0U) continue;  // warp-uniform: no live row in this warp's quarter
        const std::uint8_t* stage = smem + (s % kStagesT) * kStageBytesT;
#pragma unroll
        for (unsigned panel = 0U; panel < Panels; ++panel) {
            if (s * Panels + panel >= panels) break;
            const auto* panel_data = stage + panel * kPanelBytes;
#pragma unroll
            for (unsigned kb = 0; kb < 2U; ++kb) {
                unsigned af[kM][4], sa[kM];
                const unsigned scale_off = MxFp8 ? 0U : 4U * kb;
                const unsigned shift = MxFp8 ? 8U * (2U * (s & 1U) + kb) : 0U;
#pragma unroll
                for (unsigned mt = 0; mt < kM; ++mt) {
                    ::strix::cuda::core::ptx::ldsm_x4(af[mt], panel_data + a_off[mt] + 32U * kb);
                    sa[mt] = *reinterpret_cast<const unsigned*>(panel_data + sa_off[mt] + scale_off) >> shift;
                }
#pragma unroll
                for (unsigned t = 0; t < Terms; ++t) {  // the weight fragments af / sa feed every term
                    unsigned bq[kN / 2U][4], sb[kN];
                    const std::uint8_t* xs = panel_data + t * Layout::input_bytes;
#pragma unroll
                    for (unsigned p = 0; p < kN / 2U; ++p)
                        if (2U * p < live) ::strix::cuda::core::ptx::ldsm_x4(bq[p], xs + b_off[p] + 32U * kb);
#pragma unroll
                    for (unsigned nt = 0; nt < kN; ++nt) {
                        if (nt >= live) continue;
                        sb[nt] = *reinterpret_cast<const unsigned*>(xs + sb_off[nt] + scale_off) >> shift;
                        const unsigned* bf = bq[nt >> 1U] + 2U * (nt & 1U);
#pragma unroll
                        for (unsigned mt = 0; mt < kM; ++mt) {
                            if constexpr (MxFp8) mma_mxfp8(acc[mt][nt], af[mt], bf, sa[mt], sb[nt]);
                            else ::strix::cuda::core::nvfp4::mma_detail::m16n8k64(
                                acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sa[mt], sb[nt]);
                        }
                    }
                }
            }
        }
    }
    ::strix::cuda::core::ptx::cp_async_wait<0>();

    if constexpr (Activate) {
        if constexpr (std::is_same_v<ProjArgs, FusedGateArgs>)
            store_quantized_gate<Rows>(a, acc, first, rows, live, first_output, warp, lane,
                                       tile.weights.outer_scale, smem);
        else if constexpr (MxFp8)
            store_mxfp8_activation<Outputs, Rows>(a, acc, first, rows, live, first_output, warp, lane);
        else
            store_nvfp4_activation<Outputs, Rows>(a, acc, first, rows, live, first_output, warp, lane,
                                                  tile.weights.outer_scale);
        return;
    }
    const float outer = tile.weights.outer_scale;
#pragma unroll
    for (unsigned nt = 0; nt < kN; ++nt) {
        if (nt >= live) continue;
#pragma unroll
        for (unsigned z = 0; z < 4U; ++z) {
            const unsigned row = acc_row<Outputs, Rows>(warp, nt, lane, z);
            if (row >= rows) continue;
            const float rs = MxFp8 ? 1.0F : a.input.row_scale[image_row(row)];
#pragma unroll
            for (unsigned mt = 0; mt < kM; ++mt) {
                const std::size_t at = std::size_t{row} * tile.output_row + first_output + acc_output<Outputs>(warp, mt, lane, z);
                const float value = MxFp8 ? acc[mt][nt][z] : __fmul_rn(acc[mt][nt][z], __fmul_rn(outer, rs));
                // BF16 store (small-M policy): typed rows at Args::bf16_output, sorted row first + row (output_row counts BF16
                // elements), round to nearest even of the FP32 value. tile.output is not used.
                if constexpr (Bf16Out)
                    a.bf16_output[(first + row) * tile.output_row + first_output + acc_output<Outputs>(warp, mt, lane, z)] =
                        bf16_bits(value);
                else tile.output[at] = value;
            }
        }
    }
    if constexpr (std::is_same_v<ProjArgs, FusedDownArgs>)
        expert_fused::combine_down<Outputs, Rows>(a.tail, first, rows, first_output);
}


// ---- Small-M expert tile launch. See src/core/NOTICE.md for the tile table and grid attribution.
// A TilePolicy (grouped_w4a4_layout.hpp) is a trait of `projection`: no second body.
// Activate: the gate-up epilogue of the incumbent decode tile (SiLU*up softcapped, BF16 rows at tiles.rebase_to in sorted order).
template <class Policy, bool Bf16Out = false, bool Activate = false, class ProjArgs = contract::Args, bool EvictFirst = false>
constexpr auto small_m_projection() {
    return &projection<1U, Policy::kBN, Policy::kBM, Policy::kStages, false, Activate, EvictFirst, Policy::kPanels, Bf16Out, ProjArgs>;
}

// Plan -> tile descriptors (one thread per plan tile): plan tile i < live = TileRows{weights of expert plan[i], rows
// [i tile_rows, row_end) of the expert-sorted assignment list}. Image row of sorted row s = Args::row_index[s] (padding
// entries kPlanPadding lie past row_end and are never read). Writes the live count the projection bounds blockIdx.z by.
// Expert e's matrix is experts[e expert_stride] (stride 2 over moe_core ExpertWeights {gate_up, down}).
struct PlanDescriptorArgs {
    const std::uint32_t* plan{};
    unsigned max_ctas{}, tile_rows{};
    const packed::PackedMatrix* experts{};
    const std::uint16_t* row_base{};  // Args::row_base: sorted row s at row_base + s input_row (an index base, never read)
    float* output{};                  // FP32 rows: sorted row s at output + s output_row; null for BF16 rows (Args::bf16_output)
    std::size_t input_row{}, output_row{};
    contract::TileRows* tiles{};
    unsigned* tile_count{};
    unsigned expert_stride{1U};
    const unsigned* failure{};
};
// Descriptor i of the plan (one thread per tile; the thread of tile 0 also stores the live count).
__device__ __forceinline__ void plan_descriptor(const PlanDescriptorArgs& a, unsigned i) {
    if (a.failure && *a.failure != 0U) return;
    const unsigned word = a.plan[plan_live_word(a.max_ctas)];
    const unsigned live = word < a.max_ctas ? word : a.max_ctas;
    if (i == 0U) *a.tile_count = live;
    if (i >= live) return;
    const unsigned start = i * a.tile_rows, end = a.plan[plan_row_end_word(a.max_ctas, i)];
    const unsigned rows = end > start ? (end - start < a.tile_rows ? end - start : a.tile_rows) : 0U;
    a.tiles[i] = contract::TileRows{a.experts[std::size_t{a.plan[plan_expert_word(i)]} * a.expert_stride],
                                    a.row_base + std::size_t{start} * a.input_row,
                                    a.output ? a.output + std::size_t{start} * a.output_row : nullptr,
                                    a.input_row, a.output_row, rows};
}

// Grid (cdiv(N, BN), cdiv(tile_rows, BM), max_ctas), the reference grid with x and z swapped (z bounded by the live count).
// args.tiles: descriptors from plan_descriptor (the small-M prologue), count = max_ctas, tile_count = the live word they wrote.
template <class Policy, bool Bf16Out = false, bool Activate = false, class ProjArgs = contract::Args>
cudaError_t launch_small_m(const ProjArgs& args, unsigned max_ctas, unsigned tile_rows, cudaStream_t stream, bool evict_first = false) {
    static_assert(!Activate || Policy::kBN >= 64U, "the gate-up epilogue pairs 64-output tiles");
    // K: whole 128-input panels; a BK 256 policy runs a trailing single panel (projection: stage * Panels + panel < panels).
    if (args.tiles.outputs % Policy::kBN != 0U || args.tiles.inputs % kStageInputs != 0U || args.terms != 1U ||
        max_ctas == 0U || max_ctas > 65535U || tile_rows == 0U)
        return cudaErrorInvalidValue;
    if constexpr (Bf16Out) {
        if (args.bf16_output == nullptr) return cudaErrorInvalidValue;
    }
    if constexpr (Activate && !std::is_same_v<ProjArgs, FusedGateArgs>) {
        if (args.tiles.rebase_to == nullptr) return cudaErrorInvalidValue;
    }
    const auto kernel = evict_first ? small_m_projection<Policy, Bf16Out, Activate, ProjArgs, true>()
                                    : small_m_projection<Policy, Bf16Out, Activate, ProjArgs>();
    if constexpr (Policy::kSmemBytes > kDefaultSharedBytes) {
        const auto attr = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(Policy::kSmemBytes));
        if (attr != cudaSuccess) return attr;
    }
    const dim3 grid(args.tiles.outputs / Policy::kBN, cdiv(tile_rows, Policy::kBM), max_ctas);
    return ::strix::cuda_core::resident_tail::launch_step(kernel, grid, Policy::kThreads, Policy::kSmemBytes, stream, args);
}

}  // namespace strix::cuda::core::grouped_w4a4::sm120
