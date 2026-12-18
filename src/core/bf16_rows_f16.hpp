#pragma once
// BF16 rows x BF16 weights on the shared FP16 tall GEMM (f16_dense_tall::core<16>): y[r][o] = sum_k fp16(x[r][k]) *
// fp16(w[o][k]), up to two weight segments concatenated along the outputs in one launch (plan and admission:
// include/strix/bf16_rows_f16_plan.hpp).
//
// Class: FAST. Arithmetic contract: the core's (one FP16 WMMA chain from +0 over ascending 16-wide k units, FP32
// accumulation in hardware order) with both operands rounded from BF16 to FP16 by the _Float16 cast (RNE). A BF16 value
// is exact in FP16 inside the FP16 normal range (7 mantissa bits <= 10); FP16 subnormals keep fewer bits, magnitudes
// below 2^-25 become zero and finite values beyond the FP16 range become inf (the core's own FP16 contract). Weights are
// rounded once per CTA stage into LDS (every row wave reads the FP16 copy); the lane's row fragment is two 16-byte BF16
// loads converted in registers, the loads of unit u + 1 issued before the WMMAs of unit u (fragment_load /
// fragment_half split). Output: the core's RawStore (FP32, y[r * out_stride + o]).
#include "strix/bf16_rows_f16_plan.hpp"

#if defined(__HIPCC__)
#include "f16_dense_tall.hpp"
#include "register_schedule.hpp"

namespace strix::core::bf16_rows_f16 {
namespace tall = f16_dense_tall;
using Plan = ::strix::bf16_rows_f16::Plan;
using Segment = ::strix::bf16_rows_f16::Segment;

using Half8 = _Float16 __attribute__((ext_vector_type(8)));

// Eight BF16 values (one 16-byte word) rounded to FP16.
__device__ __forceinline__ Half8 half8(tall::U4 v) {
    Half8 h;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        h[2U * i] = static_cast<_Float16>(__builtin_bit_cast(float, v[i] << 16U));
        h[2U * i + 1U] = static_cast<_Float16>(__builtin_bit_cast(float, v[i] & 0xffff0000U));
    }
    return h;
}

struct Columns {
    const std::uint16_t* x;     // row r at x + r * x_stride (BF16)
    std::uint64_t x_stride;     // elements
    unsigned width;
    unsigned segments;
    unsigned first[::strix::bf16_rows_f16::kMaxSegments + 1U];
    const std::uint16_t* w[::strix::bf16_rows_f16::kMaxSegments];
    float* y[::strix::bf16_rows_f16::kMaxSegments];
    unsigned y_stride[::strix::bf16_rows_f16::kMaxSegments];

    // Segment of column tile t: uniform per CTA (segments are whole 16-tile CTA columns).
    __device__ __forceinline__ unsigned segment(unsigned t) const { return segments > 1U && t >= first[1] ? 1U : 0U; }

    __device__ __forceinline__ tall::ColumnTile tile(unsigned t) const {
        const unsigned s = segment(t);
        return {nullptr, y[s] + static_cast<std::size_t>(t - first[s]) * 16U, y_stride[s], true};
    }

    // stage() in two steps for the core's split schedule (f16_dense_tall.hpp ColsStageSplit): stage_load issues the
    // eight 16-byte BF16 loads of the next stage, stage_decode rounds them to FP16 after the stage's WMMAs. In one step
    // the rounding stood in front of the WMMAs and every stager waited there for the loads it had just issued (ISA:
    // s_waitcnt vmcnt ahead of each cast group, 0 WMMAs hiding the 8 loads). stage() is their composition: same bits.
    // The split holds the eight raw words (32 VGPRs) across the WMMAs (254 of 256 VGPRs, clang 23), so it is bound
    // only under STRIX_STAGE_WAIT_BEHIND_WMMA (register_schedule.hpp); otherwise the core sees stage() alone and
    // keeps the one-step schedule.
#if STRIX_STAGE_WAIT_BEHIND_WMMA
    struct StageRaw {
        tall::U4 q0, q1, q2, q3, q4, q5, q6, q7;  // named members: the words stay in registers across the WMMAs
    };
    __device__ __forceinline__ StageRaw stage_load(unsigned t, unsigned col, unsigned unit) const {
        const unsigned s = segment(t);
        const auto* src = reinterpret_cast<const tall::U4*>(
            w[s] + (static_cast<std::size_t>(t - first[s]) * 16U + col) * width + static_cast<std::size_t>(unit) * 16U);
        return {src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]};
    }
    __device__ __forceinline__ void stage_decode(const StageRaw& r, tall::U4* nb) const {
        const tall::U4 q[8] = {r.q0, r.q1, r.q2, r.q3, r.q4, r.q5, r.q6, r.q7};
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) nb[i] = __builtin_bit_cast(tall::U4, half8(q[i]));
    }
    __device__ __forceinline__ void stage(unsigned t, unsigned col, unsigned unit, tall::U4* nb) const {
        stage_decode(stage_load(t, col, unit), nb);
    }
#else
    __device__ __forceinline__ void stage(unsigned t, unsigned col, unsigned unit, tall::U4* nb) const {
        const unsigned s = segment(t);
        const auto* src = reinterpret_cast<const tall::U4*>(
            w[s] + (static_cast<std::size_t>(t - first[s]) * 16U + col) * width + static_cast<std::size_t>(unit) * 16U);
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) nb[i] = __builtin_bit_cast(tall::U4, half8(src[i]));
    }
#endif

    struct RawRow {
        tall::U4 lo, hi;
    };
    __device__ __forceinline__ RawRow fragment_load(unsigned row, unsigned unit) const {
        const auto* src = reinterpret_cast<const tall::U4*>(x + row * x_stride + static_cast<std::size_t>(unit) * 16U);
        return {src[0], src[1]};
    }
    __device__ __forceinline__ tall::Half16 fragment_half(const RawRow& raw) const {
        const Half8 a = half8(raw.lo), b = half8(raw.hi);
        return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }
    __device__ __forceinline__ tall::Half16 fragment(unsigned row, unsigned unit) const {
        return fragment_half(fragment_load(row, unit));
    }
};

__global__ __launch_bounds__(256) void kernel(Columns cols, unsigned rows) {
    __shared__ tall::Storage<16> lds;
    tall::core<16>(nullptr, cols.width, rows, cols, lds, tall::RawStore{});
}

// Columns of an admitted plan (plan.ok) over the same rows / width / input / segments it was built from.
inline Columns columns(const Plan& p, std::uint32_t width, const std::uint16_t* input, std::uint64_t in_stride,
    const Segment* segments) {
    Columns c{};
    c.x = input;
    c.x_stride = in_stride;
    c.width = width;
    c.segments = p.segments;
    for (unsigned s = 0; s <= p.segments; ++s) c.first[s] = p.first_tile[s];
    for (unsigned s = 0; s < p.segments; ++s) {
        c.w[s] = reinterpret_cast<const std::uint16_t*>(segments[s].weights);
        c.y[s] = reinterpret_cast<float*>(segments[s].out);
        c.y_stride[s] = segments[s].out_stride;
    }
    return c;
}

// One launch: grid.x = row blocks (the row blocks of one CTA column share its weights in L2), grid.y = CTA columns.
inline void launch(const Plan& p, const Columns& cols, std::uint32_t rows, hipStream_t stream) {
    STRIX_HIP_LAUNCH(Rdna3Layout, kernel<<<dim3(p.row_blocks, p.column_blocks), 256, 0, stream>>>(cols, rows));
}

}  // namespace strix::core::bf16_rows_f16
#endif
