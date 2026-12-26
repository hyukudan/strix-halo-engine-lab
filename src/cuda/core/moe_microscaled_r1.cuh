#pragma once

#include "core/gemv_rows.hpp"
#include "core/streaming_weight_load.hpp"
#include "moe_core/microscaled_r1_cuda_plan.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <cuda_runtime.h>

namespace strix::moe_core::microscaled_r1::cuda_body {

namespace packed = weight::microscaled;
namespace scalar = weight::scalar_float;

__device__ __forceinline__ float low_bf16(unsigned pair) { return scalar::u2f(pair << 16U); }
__device__ __forceinline__ float high_bf16(unsigned pair) { return scalar::u2f(pair & 0xffff0000U); }

__device__ __forceinline__ float2 input_pair(const float* input) {
    return {scalar::bf16_round(input[0]), scalar::bf16_round(input[1])};
}

__device__ __forceinline__ float2 input_pair(const std::uint16_t* input) {
    return {low_bf16(input[0]), low_bf16(input[1])};
}

__device__ __forceinline__ float2 aligned_input_pair(const float* input) {
    const auto pair = __ldg(reinterpret_cast<const float2*>(input));
    return {scalar::bf16_round(pair.x), scalar::bf16_round(pair.y)};
}

__device__ __forceinline__ float2 aligned_input_pair(const std::uint16_t* input) {
    const auto pair = __ldg(reinterpret_cast<const unsigned*>(input));
    return {low_bf16(pair), high_bf16(pair)};
}

__device__ __forceinline__ unsigned e4m3_half_pair(unsigned code) {
    unsigned result;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }"
        : "=r"(result) : "r"(code));
    return result;
}

__device__ __forceinline__ unsigned e2m1_half_pair_portable(unsigned bits) {
    // E2M1 values have zero in the low byte of FP16. Select the two high
    // magnitude bytes and copy each sign bit, including the sign of zero.
    const unsigned select = ((bits & 0x07U) << 4U) | ((bits & 0x70U) << 8U);
    const unsigned signs = ((bits & 0x08U) << 12U) | ((bits & 0x80U) << 24U);
    return __byte_perm(0x3e3c3800U, 0x46444240U, select) | signs;
}

__device__ __forceinline__ unsigned e2m1_half_pair(unsigned bits) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    unsigned halves;
    asm("{ .reg .b8 byte; cvt.u8.u32 byte, %1; cvt.rn.f16x2.e2m1x2 %0, byte; }"
        : "=r"(halves) : "r"(bits & 0xffU));
    return halves;
#else
    return e2m1_half_pair_portable(bits);
#endif
}

__device__ __forceinline__ unsigned scale_and_round(unsigned halves, float scale) {
    float lo, hi;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(lo), "=f"(hi) : "r"(halves));
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(__fmul_rn(hi, scale)), "f"(__fmul_rn(lo, scale)));
    return result;
}

template <class Operand>
__device__ __forceinline__ unsigned decode(const Operand& weights, unsigned bits, std::uint8_t scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if constexpr (Operand::kNvfp4) {
        if (scale <= 0x7eU && (scalar::f2u(weights.matrix.outer_scale) & 0x7fffffffU) < 0x7f800000U) {
            unsigned halves = e2m1_half_pair(bits);
            const unsigned scales = __byte_perm(e4m3_half_pair(scale), 0U, 0x1010U);
            // E2M1 times finite E4M3 has at most six significant bits.
            // Its nonzero magnitude is in [2^-10, 2688], so this product is exact in FP16.
            asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(halves) : "r"(scales));
            return scale_and_round(halves, weights.matrix.outer_scale);
        }
    } else {
        if (scale != 0xffU && (bits & 0x007fU) != 0x007fU && (bits & 0x7f00U) != 0x7f00U) {
            return scale_and_round(e4m3_half_pair(bits), Operand::decode_scale(scale));
        }
    }
#endif
    // Preserve the incumbent scalar decoder's handling of special values and older targets.
    return weights.decode_pair(reinterpret_cast<const std::uint8_t*>(&bits), Operand::decode_scale(scale));
}

__device__ __forceinline__ void accumulate(unsigned pair, float2 input, float& sum) {
    sum = __fmaf_rn(low_bf16(pair), input.x, sum);
    sum = __fmaf_rn(high_bf16(pair), input.y, sum);
}

// One warp owns a packed weight tile. Above the register input cap, copy the tile once from global memory and
// reuse it from shared memory for the remaining inputs. The tile retains the original code and scale bytes.
template <class T>
__device__ __forceinline__ void copy_union_row(T* dst, const T* src, unsigned count, unsigned lane) {
    for (unsigned i = lane; i < count; i += 32U) dst[i] = src[i];
}

template <packed::MatrixFormat Format, unsigned Columns, unsigned Outputs>
__device__ __forceinline__ packed::PackedMatrix stage_union_weights(const packed::PackedMatrix& matrix,
                                                                    unsigned col, unsigned stride, unsigned live,
                                                                    unsigned width, unsigned lane,
                                                                    unsigned* warp_tile) {
    using Operand = packed::PackedOperand<Format>;
    const unsigned code_bytes = Operand::kNvfp4 ? width / 2U : width;
    const unsigned scale_bytes = width / static_cast<unsigned>(Operand::kBlockColumns);
    auto* codes = reinterpret_cast<std::uint8_t*>(warp_tile);
    auto* scales = codes + Outputs * code_bytes;
    __syncwarp();  // a preceding expert may still be reading this warp's tile
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        const unsigned offset = i % Columns;
        if (offset >= live) continue;
        const auto row = Operand{matrix}.tile16_address(col + offset + (i / Columns) * stride, 0U);
        auto* dst = codes + i * code_bytes;
        if (reinterpret_cast<std::uintptr_t>(row.codes) % sizeof(uint4) == 0U &&
            reinterpret_cast<std::uintptr_t>(dst) % sizeof(uint4) == 0U &&
            code_bytes % sizeof(uint4) == 0U) {
            copy_union_row(reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(row.codes),
                           code_bytes / sizeof(uint4), lane);
        } else if (reinterpret_cast<std::uintptr_t>(row.codes) % sizeof(unsigned) == 0U) {
            copy_union_row(reinterpret_cast<unsigned*>(dst), reinterpret_cast<const unsigned*>(row.codes),
                           code_bytes / sizeof(unsigned), lane);
        } else {
            copy_union_row(dst, row.codes, code_bytes, lane);
        }
        auto* scale_dst = scales + i * scale_bytes;
        if (reinterpret_cast<std::uintptr_t>(row.scale_code) % sizeof(unsigned) == 0U &&
            reinterpret_cast<std::uintptr_t>(scale_dst) % sizeof(unsigned) == 0U &&
            scale_bytes % sizeof(unsigned) == 0U) {
            copy_union_row(reinterpret_cast<unsigned*>(scale_dst), reinterpret_cast<const unsigned*>(row.scale_code),
                           scale_bytes / sizeof(unsigned), lane);
        } else {
            copy_union_row(scale_dst, row.scale_code, scale_bytes, lane);
        }
    }
    __syncwarp();
    return {codes, scales, Outputs, width, matrix.outer_scale, packed::RowOrder::contiguous};
}

// The packed dot for the inputs whose bit is set in `mask` (bit n = inputs[n], mask < 2^Inputs) against the same weight rows. Every code word and block scale is
// loaded and decoded once and accumulated into each input's own accumulators: per input the lane chunks, decode, FMA
// order and butterfly are those of a one-input dot, so out[n] is bitwise the dot of inputs[n] alone (the expert union of
// a rows launch reads each expert once for all its routed rows). The aligned run path and the short / unaligned scalar
// path give the same bits (same per-lane K sequence 2 lane + 64 j, decode == decode_pair), so one alignment decision
// for all inputs keeps every input's bits.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, bool Union = false,
          class Input>
__device__ __forceinline__ void dot_masked_inputs(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                                  unsigned live, const Input* const (&inputs)[Inputs], unsigned mask,
                                                  unsigned width, unsigned lane, float (*out)[Outputs],
                                                  bool shared_weights = false, bool allow_aligned = true, bool stream_weights = false) {
    using Operand = packed::PackedOperand<Format>;
    using Run = CudaRun<Operand::kNvfp4 ? 1U : 2U, Operand::kBlockColumns>;
    constexpr unsigned values_per_byte = Operand::kNvfp4 ? 2U : 1U;
    constexpr unsigned warp_mask = 0xffffffffU;
    const Operand weights{matrix};
    typename Operand::Tile16Address rows[Outputs];
    bool aligned = allow_aligned && matrix.columns % (Run::kWordBytes * values_per_byte) == 0U &&
                   reinterpret_cast<std::uintptr_t>(matrix.codes) % Run::kWordBytes == 0U &&
                   reinterpret_cast<std::uintptr_t>(inputs[0]) % (2U * sizeof(Input)) == 0U;
#pragma unroll
    for (unsigned n = 1; n < Inputs; ++n) {
        if ((mask >> n) & 1U) aligned = aligned && reinterpret_cast<std::uintptr_t>(inputs[n]) % (2U * sizeof(Input)) == 0U;
    }
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        const unsigned offset = i % Columns < live ? i % Columns : 0U;
        rows[i] = weights.tile16_address(col + offset + (i / Columns) * stride, 0U);
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) out[n][i] = 0.0F;
    }

    const unsigned full = aligned ? width / Run::kColumns * Run::kColumns : 0U;
    const auto load_run = [&](unsigned base, unsigned (&codes)[Outputs], unsigned (&scales)[Outputs]) {
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            const auto* code = reinterpret_cast<const unsigned*>(rows[i].codes + base / values_per_byte) + lane;
            const auto* scale = rows[i].scale_code + base / Operand::kBlockColumns + (lane & (Run::kScales - 1U));
            if (shared_weights) codes[i] = *code;
            else if (stream_weights) codes[i] = core::streaming_weight_load(code, true);
            else codes[i] = __ldg(code);
            scales[i] = shared_weights ? *scale : __ldg(scale);
        }
    };
    // Keep the next packed run in flight while this run decodes and accumulates. The rows and step dots keep their
    // low-register schedule (<= 48/64 regs/thread for full sm_120a occupancy, zero spills).
    unsigned codes[Outputs], scales[Outputs];
    if constexpr (Union) {
        if (full != 0U) load_run(0U, codes, scales);
    }
    for (unsigned base = 0; base < full; base += Run::kColumns) {
        unsigned next_codes[Outputs], next_scales[Outputs];
        if constexpr (Union) {
            if (base + Run::kColumns < full) load_run(base + Run::kColumns, next_codes, next_scales);
        } else {
            load_run(base, codes, scales);
        }
#pragma unroll 1
        for (unsigned stripe = 0; stripe < Run::kPairsPerWord; ++stripe) {
            float2 x[Inputs];
#pragma unroll
            for (unsigned n = 0; n < Inputs; ++n) {
                if ((mask >> n) & 1U) x[n] = aligned_input_pair(inputs[n] + base + stripe * Run::kStripeColumns + 2U * lane);
            }
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                const unsigned word = __shfl_sync(warp_mask, codes[i], Run::code_lane(stripe, lane));
                const auto scale = static_cast<std::uint8_t>(__shfl_sync(warp_mask, scales[i], Run::scale_lane(stripe, lane)));
                const unsigned pair = decode(weights, word >> Run::code_shift(lane), scale);
#pragma unroll
                for (unsigned n = 0; n < Inputs; ++n) {
                    if ((mask >> n) & 1U) accumulate(pair, x[n], out[n][i]);
                }
            }
        }
        if constexpr (Union) {
            if (base + Run::kColumns < full) {
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) {
                    codes[i] = next_codes[i];
                    scales[i] = next_scales[i];
                }
            }
        }
    }

    // Packed 64-column stripes for aligned single-input NVFP4 widths not divisible by 256 (e.g. I=1152 down_combine),
    // eliminating the scalar decode_pair tail while keeping multi-input/union kernels at their baseline register budget.
    unsigned tail_base = full;
    if constexpr (Operand::kNvfp4 && !Union && Inputs == 1U) {
        if (aligned) {
            constexpr unsigned kStripeWords = Run::kLanes / Run::kPairsPerWord;
            constexpr unsigned kStripeScales = Run::kStripeColumns / Operand::kBlockColumns;
            for (; tail_base + Run::kStripeColumns <= width; tail_base += Run::kStripeColumns) {
                unsigned tcodes[Outputs], tscales[Outputs];
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) {
                    if (lane < kStripeWords) {
                        const auto* cp = reinterpret_cast<const unsigned*>(rows[i].codes + tail_base / values_per_byte) + lane;
                        tcodes[i] = shared_weights ? *cp : (stream_weights ? core::streaming_weight_load(cp, true) : __ldg(cp));
                    }
                    if (lane < kStripeScales) {
                        const auto* sp = rows[i].scale_code + tail_base / Operand::kBlockColumns + lane;
                        tscales[i] = shared_weights ? *sp : __ldg(sp);
                    }
                }
                float2 x[Inputs];
#pragma unroll
                for (unsigned n = 0; n < Inputs; ++n) {
                    if ((mask >> n) & 1U) x[n] = aligned_input_pair(inputs[n] + tail_base + 2U * lane);
                }
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) {
                    const unsigned word = __shfl_sync(warp_mask, tcodes[i], Run::code_lane(0U, lane));
                    const auto scale = static_cast<std::uint8_t>(__shfl_sync(warp_mask, tscales[i], Run::scale_lane(0U, lane)));
                    const unsigned pair = decode(weights, word >> Run::code_shift(lane), scale);
#pragma unroll
                    for (unsigned n = 0; n < Inputs; ++n) {
                        if ((mask >> n) & 1U) accumulate(pair, x[n], out[n][i]);
                    }
                }
            }
        }
    }

    // Short and unaligned rows use the same order and exact scalar operand decoder.
    for (unsigned k = tail_base + 2U * lane; k < width; k += Run::kStripeColumns) {
        float2 x[Inputs];
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
            if ((mask >> n) & 1U) x[n] = input_pair(inputs[n] + k);
        }
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            const auto scale = Operand::decode_scale(rows[i].scale_code[k / Operand::kBlockColumns]);
            const unsigned pair = weights.decode_pair(rows[i].codes + k / values_per_byte, scale);
#pragma unroll
            for (unsigned n = 0; n < Inputs; ++n) {
                if ((mask >> n) & 1U) accumulate(pair, x[n], out[n][i]);
            }
        }
    }
#pragma unroll
    for (unsigned n = 0; n < Inputs; ++n) {
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            if ((mask >> n) & 1U) out[n][i] = core::gemv_rows::butterfly_sum(out[n][i]);
        }
    }
}

// Small windows fit in the dot's input registers, so they can compile out packed shared staging.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Outputs, bool CanStage = true,
          bool Prefetch = CanStage>
struct UnionWeightTile {
    packed::PackedMatrix matrix;
    unsigned col, stride, live, width;
    bool staged, allow_aligned;

    __device__ __forceinline__ UnionWeightTile(const packed::PackedMatrix& source, unsigned first, unsigned half_stride,
                                              unsigned live_columns, unsigned k, unsigned lane, bool stage,
                                              unsigned* scratch, unsigned warp_words)
        : matrix(source), col(first), stride(half_stride), live(live_columns), width(k), staged(CanStage && stage),
          allow_aligned(reinterpret_cast<std::uintptr_t>(source.codes) % sizeof(unsigned) == 0U) {
        if (staged) {
            matrix = stage_union_weights<Format, Columns, Outputs>(source, col, stride, live, width, lane,
                                                                    scratch + (threadIdx.x / 32U) * warp_words);
            col = 0U;
            stride = Columns;
        }
    }

    template <unsigned Inputs, class Input>
    __device__ __forceinline__ void dot(const Input* const (&inputs)[Inputs], unsigned count, unsigned lane,
                                       float (&out)[Inputs][Outputs]) const {
        dot_masked_inputs<Format, Columns, Inputs, Outputs, Prefetch>(matrix, col, stride, live, inputs,
                                                                 (1U << count) - 1U, width, lane, out, staged,
                                                                 allow_aligned);
    }
};

// The first `count` inputs (count <= Inputs): the expert union of a rows launch.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, class Input>
__device__ __forceinline__ void dot_inputs(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                           unsigned live, const Input* const (&inputs)[Inputs], unsigned count,
                                           unsigned width, unsigned lane, float (&out)[Inputs][Outputs]) {
    dot_masked_inputs<Format, Columns>(matrix, col, stride, live, inputs, (1U << count) - 1U, width, lane, out);
}

// Rows of one contiguous input block (row r at input + r * input_stride) selected by `mask`: the step-row dot of
// the descriptor-masked launches. Same per-row bits as a one-input dot.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Rows, unsigned Outputs, class Input>
__device__ __forceinline__ void dot_step_rows(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                              unsigned live, const Input* input, std::size_t input_stride,
                                              unsigned mask, unsigned width, unsigned lane, float (*out)[Outputs]) {
    const Input* inputs[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) inputs[r] = input + r * input_stride;
    dot_masked_inputs<Format, Columns>(matrix, col, stride, live, inputs, mask, width, lane, out);
}

// One input: the incumbent decode dot.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Outputs, class Input>
__device__ __forceinline__ void dot_rows(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                         unsigned live, const Input* input, unsigned width, unsigned lane,
                                         float (&out)[Outputs], bool stream_weights = false) {
    const Input* const inputs[1] = {input};
    float one[1][Outputs];
    dot_masked_inputs<Format, Columns>(matrix, col, stride, live, inputs, 1U, width, lane, one,
                                       false, true, stream_weights);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) out[i] = one[0][i];
}

} // namespace strix::moe_core::microscaled_r1::cuda_body
