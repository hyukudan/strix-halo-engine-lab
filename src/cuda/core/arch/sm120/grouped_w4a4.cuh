#pragma once
// sm_120 body of the grouped W4A4 expert projection (contract and identity: moe_core/grouped_w4a4.hpp; stage layout and
// coordinate maps: grouped_w4a4_layout.hpp). The activation quantiser is the family rule of nvfp4_tile.cuh (encode_values),
// stored canonically.
#include <cuda_runtime.h>

#include "moe_core/expert_activation.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "grouped_w4a4_layout.hpp"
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
template <class T, bool Mse = false, unsigned Terms = 1U>
__global__ void __launch_bounds__(256) quantize_rows(const contract::QuantizeArgs<T> a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    if (a.failure && *a.failure != 0U) return;
    const unsigned lane = threadIdx.x & 31U, row = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (row >= a.rows) return;
    const std::size_t source_row = a.index ? a.index[row] : row;
    const T* src = a.source + source_row * a.source_row;
    constexpr unsigned kPerVec = 16U / sizeof(T);
    float amax = 0.f;
    for (unsigned i = lane; i < a.width / kPerVec; i += 32U) amax = fmaxf(amax, quant::abs_max16(src, i));
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const float ts = __fdiv_rn(amax, contract::kRowScaleDiv);
    std::uint8_t* codes = a.output.codes + std::size_t{row} * a.output.code_row;
    std::uint8_t* scales = a.output.scales + std::size_t{row} * a.output.scale_row;
    if (lane == 0U) a.output.row_scale[row] = ts;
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

// cp.async has no L1 eviction qualifier. Stage immutable expert weights via
// registers for the eviction arm. The CTA barrier publishes these stores.
template <unsigned Bytes>
__device__ __forceinline__ void copy_weight_evict_first(std::uint32_t dst, const void* src) {
    if constexpr (Bytes == 16U) {
        asm volatile("{ .reg .b32 w<4>;\n"
                     "ld.global.L1::evict_first.v4.b32 {w0,w1,w2,w3}, [%1];\n"
                     "st.shared.v4.b32 [%0], {w0,w1,w2,w3}; }"
                     :: "r"(dst), "l"(src) : "memory");
    } else if constexpr (Bytes == 8U) {
        asm volatile("{ .reg .b64 w;\n"
                     "ld.global.L1::evict_first.b64 w, [%1];\n"
                     "st.shared.b64 [%0], w; }"
                     :: "r"(dst), "l"(src) : "memory");
    } else {
        static_assert(Bytes == 4U);
        asm volatile("{ .reg .b32 w;\n"
                     "ld.global.L1::evict_first.b32 w, [%1];\n"
                     "st.shared.b32 [%0], w; }"
                     :: "r"(dst), "l"(src) : "memory");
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
          bool EvictFirst = false>
__global__ void __launch_bounds__((TileLayout<Outputs, Rows>::threads), 1) projection(const contract::Args a, bool overlap) {
    ::strix::cuda_core::resident_tail::enter_if(overlap);
    static_assert(Terms == 1U || Terms == 2U, "one or two terms");
    static_assert(!MxFp8 || Terms == 1U);
    static_assert(!Activate || (Terms == 1U && Outputs == kOutputs));
    constexpr auto kInputsPerStage = MxFp8 ? contract::kMxStageInputs : kStageInputs;
    constexpr auto kScaleGroup = MxFp8 ? contract::kMxGroup : contract::kGroup;
    using Layout = TileLayout<Outputs, Rows>;
    constexpr unsigned kStageBytesT = Layout::stage_size(Terms), kStagesT = Stages;
    constexpr unsigned kStageRows = Outputs + Terms * Rows;
    constexpr unsigned kCodeChunksT = 4U * kStageRows / Layout::threads;
    constexpr unsigned kScaleChunksT = (kStageRows + Layout::threads - 1U) / Layout::threads;
    constexpr unsigned kN = Layout::row_fragments;
    static_assert(4U * kStageRows % Layout::threads == 0U);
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
        const Chunk c = code_chunk<Outputs, Rows>(thread, j);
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
        scale_ok[j] = scale_issue[j] = thread + Layout::threads * j < kStageRows;
        if (!scale_issue[j]) continue;
        const Chunk sc = scale_chunk<Outputs, Rows>(thread, j);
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
    const std::uint64_t weight_policy = !EvictFirst && overlap ? ptx::cp_async_streaming_policy() : 0U;
    const auto load = [&](unsigned stage, unsigned slot) {
#pragma unroll
        for (unsigned j = 0; j < kCodeChunksT; ++j) {
            if (!code_issue[j]) continue;
            const auto dst = code_dst[j] + slot * kStageBytesT;
            const auto* src = code_src[j] + std::size_t{kCodeBytes} * stage;
            const bool weight = !code_chunk<Outputs, Rows>(thread, j).activation;
            if constexpr (EvictFirst) {
                if (weight) {
                    copy_weight_evict_first<16U>(dst, src);
                    continue;
                }
            }
            if (overlap && weight)
                ptx::cp_async16_streaming(dst, src, weight_policy);
            else
                ptx::cp_async16_zfill(dst, src, code_ok[j]);
        }
#pragma unroll
        for (unsigned j = 0; j < kScaleChunksT; ++j) {
            if (!scale_issue[j]) continue;
            const auto dst = scale_dst[j] + slot * kStageBytesT;
            // Both MXFP8 K64 stages in a pair read the same aligned four
            // UE8M0 bytes. The MMA selects the two bytes for its own stage.
            const auto* src = scale_src[j] + (MxFp8 ? 4U * (stage / 2U) : std::size_t{kScaleBytes} * stage);
            if constexpr (EvictFirst) {
                if (!scale_chunk<Outputs, Rows>(thread, j).activation) {
                    copy_weight_evict_first<MxFp8 ? 4U : kScaleBytes>(dst, src);
                    continue;
                }
            }
            if constexpr (MxFp8) ptx::cp_async4_zfill(dst, src, scale_ok[j]);
            else ptx::cp_async8_zfill(dst, src, scale_ok[j]);
        }
    };

    // Fragment offsets inside a stage (64-input block kb adds 32 B to codes, 4 B to scales; term t: stage rows + 128 t, t kXBytes).
    const unsigned live = live_blocks<Outputs, Rows>(warp, rows);
    unsigned a_off[4], sa_off[4], b_off[kN / 2U], sb_off[kN];
#pragma unroll
    for (unsigned mt = 0; mt < 4U; ++mt) {
        a_off[mt] = stage_offset<Outputs>(false, ldsm_a_row<Outputs>(warp, mt, lane), ldsm_a_byte(0U, lane));
        sa_off[mt] = stage_offset<Outputs>(false, a_scale_row<Outputs>(warp, mt, lane), scale_byte(0U));
    }
#pragma unroll
    for (unsigned p = 0; p < kN / 2U; ++p)
        b_off[p] = stage_offset<Outputs>(true, ldsm_b_row<Outputs, Rows>(warp, p, lane), ldsm_b_byte(0U, lane));
#pragma unroll
    for (unsigned nt = 0; nt < kN; ++nt)
        sb_off[nt] = stage_offset<Outputs>(true, b_scale_row<Outputs, Rows>(warp, nt, lane), scale_byte(0U));

    const unsigned stages = args.inputs / kInputsPerStage;
    float acc[4][kN][4]{};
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
        for (unsigned kb = 0; kb < 2U; ++kb) {
            unsigned af[4][4], sa[4];
            const unsigned scale_off = MxFp8 ? 0U : 4U * kb;
            const unsigned shift = MxFp8 ? 8U * (2U * (s & 1U) + kb) : 0U;
#pragma unroll
            for (unsigned mt = 0; mt < 4U; ++mt) {
                ::strix::cuda::core::ptx::ldsm_x4(af[mt], stage + a_off[mt] + 32U * kb);
                sa[mt] = *reinterpret_cast<const unsigned*>(stage + sa_off[mt] + scale_off) >> shift;
            }
#pragma unroll
            for (unsigned t = 0; t < Terms; ++t) {  // the weight fragments af / sa feed every term
                unsigned bq[kN / 2U][4], sb[kN];
                const std::uint8_t* xs = stage + t * Layout::input_bytes;
#pragma unroll
                for (unsigned p = 0; p < kN / 2U; ++p)
                    if (2U * p < live) ::strix::cuda::core::ptx::ldsm_x4(bq[p], xs + b_off[p] + 32U * kb);
#pragma unroll
                for (unsigned nt = 0; nt < kN; ++nt) {
                    if (nt >= live) continue;
                    sb[nt] = *reinterpret_cast<const unsigned*>(xs + sb_off[nt] + scale_off) >> shift;
                    const unsigned* bf = bq[nt >> 1U] + 2U * (nt & 1U);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt) {
                        if constexpr (MxFp8) mma_mxfp8(acc[mt][nt], af[mt], bf, sa[mt], sb[nt]);
                        else ::strix::cuda::core::nvfp4::mma_detail::m16n8k64(
                            acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sa[mt], sb[nt]);
                    }
                }
            }
        }
    }
    ::strix::cuda::core::ptx::cp_async_wait<0>();

    if constexpr (Activate) {
        if constexpr (MxFp8)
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
            for (unsigned mt = 0; mt < 4U; ++mt)
                tile.output[std::size_t{row} * tile.output_row + first_output + acc_output<Outputs>(warp, mt, lane, z)] =
                    MxFp8 ? acc[mt][nt][z] : __fmul_rn(acc[mt][nt][z], __fmul_rn(outer, rs));
        }
    }
}

}  // namespace strix::cuda::core::grouped_w4a4::sm120
