#pragma once

#include "core/short_convolution.hpp"
#include "strix/device/launch_geometry.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "strix/weight/formats/scalar_float.hpp"
#endif

namespace strix::moe_core::grouped_rows {

struct GatherArgs {
    const float* input;                  // Source token rows, FP32.
    std::size_t input_stride;            // Elements.
    const std::uint32_t* assignment_rows; // Expert-major assignment -> source token.
    unsigned assignments;
    unsigned width;
    std::uint16_t* grouped;              // Expert-major activation rows, BF16.
    std::size_t grouped_stride;          // Elements.
    const unsigned* failure = nullptr;  // Optional device plan failure word.
    // CUDA: launch the early-release instance (the successor is a PDL tall projection: grouped_plan_tile::tall_pdl_process).
    bool release_dependents = false;
};

struct CombineArgs {
    const float* grouped;                // Expert-major down-projection rows, FP32.
    std::size_t grouped_stride;
    const std::uint32_t* combine_rows;    // [token][expert in ascending order] -> grouped row.
    const float* assignment_weights;     // One FP32 route weight per grouped row.
    unsigned rows;
    unsigned top_k;
    unsigned width;
    float* output;                       // Token rows, BF16-rounded values stored as FP32.
    std::size_t output_stride;
    const unsigned* failure = nullptr;
};

#if defined(__HIPCC__)
// CombineArgs on the BF16 image of the down rows (core::f16_tile_gemm::Bf16NanExactStore): grouped[i] is
// bf16_encode(down sum i), exact[i] is the FP32 sum itself wherever it is a NaN (any other element is never read),
// and *nan_seen is nonzero once a launch of this stream stored a NaN sum. Half the read of CombineArgs.
struct CombineImageArgs {
    const std::uint16_t* grouped;
    const float* exact;
    const unsigned* nan_seen;
    std::size_t grouped_stride;          // Elements, of grouped and of exact.
    const std::uint32_t* combine_rows;
    const float* assignment_weights;
    unsigned rows;
    unsigned top_k;
    unsigned width;
    float* output;
    std::size_t output_stride;
    const unsigned* failure = nullptr;
};
#endif

// Window tail of the combine (visit cut, exec/row_epilogue_plan.hpp): the per-channel consumers of the combined rows
// of a decode window of one sequence, run by the thread that combined the channel: the tape store of the combined
// rows, their causal convolution (rounded store when round_convolution), the residual add and the history commit.
struct CombineWindowTail {
    core::ShortConvolution plan{};
    const float* taps = nullptr;      // [plan.taps][width]
    float* history = nullptr;         // [plan.taps - 1][width]
    float* tape = nullptr;            // [rows][width] or null: receives the combined rows
    float* output = nullptr;          // [rows][width]: the convolved rows, or their sum with `residual`
    const float* residual = nullptr;  // [rows][width] or null; may be `output` itself
    bool convolution_first = false;   // operand order of the residual add
    bool round_sum = false;           // the add's own BF16 round
    bool round_convolution = false;
};

inline constexpr unsigned kCombineWindowMaxRows = 64U;

// Shape and aliasing of combine + tail as one launch. A thread owns its channel of every row, so each element is read
// before the same thread stores it (`residual` may be `output` itself); nothing the tail writes may share a byte with
// an operand another channel's thread reads.
[[nodiscard]] inline bool combine_window_admits(const CombineArgs& args, const CombineWindowTail& tail) {
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!args.grouped || !args.combine_rows || !args.assignment_weights || !args.output || args.top_k == 0U ||
        args.width == 0U || args.grouped_stride < args.width || args.output_stride != args.width ||
        args.rows < 2U || args.rows > kCombineWindowMaxRows ||
        args.rows > std::numeric_limits<std::uint32_t>::max() / args.top_k ||
        args.rows > max_elements / args.top_k / args.grouped_stride)
        return false;
    if (!core::valid_short_convolution_plan(tail.plan) || tail.plan.channels != args.width ||
        tail.plan.dynamic_groups != 0U || !tail.taps || !tail.output || (tail.plan.taps > 1U && !tail.history))
        return false;
    const std::size_t rows_bytes = std::size_t{args.rows} * args.width * sizeof(float);
    struct Range {
        const void* data;
        std::size_t bytes;
    };
    const auto disjoint = [](const Range& a, const Range& b) {
        if (!a.data || !b.data || a.bytes == 0U || b.bytes == 0U) return true;
        const auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
        return x + a.bytes <= y || y + b.bytes <= x;
    };
    const std::size_t assignments = std::size_t{args.rows} * args.top_k;
    const Range reads[] = {{args.grouped, assignments * args.grouped_stride * sizeof(float)},
                           {args.combine_rows, assignments * sizeof(std::uint32_t)},
                           {args.assignment_weights, assignments * sizeof(float)},
                           {tail.taps, tail.plan.taps * std::size_t{args.width} * sizeof(float)},
                           {args.failure, sizeof(unsigned)}};
    const Range writes[] = {{args.output, rows_bytes},
                            {tail.history, (tail.plan.taps - 1U) * std::size_t{args.width} * sizeof(float)},
                            {tail.tape, rows_bytes},
                            {tail.output, rows_bytes}};
    const Range residual{tail.residual, rows_bytes};
    for (const auto& write : writes) {
        for (const auto& read : reads)
            if (!disjoint(write, read)) return false;
        for (const auto& other : writes)
            if (&other != &write && !disjoint(write, other)) return false;
        if (write.data != tail.output && !disjoint(write, residual)) return false;
    }
    return tail.residual == nullptr || tail.residual == tail.output || disjoint({tail.output, rows_bytes}, residual);
}

inline constexpr unsigned kThreads = 256U;
inline constexpr unsigned kGridRows = 65535U;

constexpr device::LaunchGeometry row_launch(unsigned width, unsigned rows) {
    return {{(width - 1U) / kThreads + 1U, std::min(rows, kGridRows), 1}, {kThreads, 1, 1}, 0};
}

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace detail {

#if defined(__HIPCC__)
using Error = hipError_t;
using Stream = hipStream_t;
inline constexpr Error success = hipSuccess;
inline constexpr Error invalid = hipErrorInvalidValue;
inline Error launch_error() { return hipGetLastError(); }
#else
using Error = cudaError_t;
using Stream = cudaStream_t;
inline constexpr Error success = cudaSuccess;
inline constexpr Error invalid = cudaErrorInvalidValue;
inline Error launch_error() { return cudaGetLastError(); }
#endif

template <bool PreserveNaN>
__device__ __forceinline__ float rounded_bf16(float value) {
    namespace bf16 = weight::scalar_float;
    if constexpr (PreserveNaN) {
        if ((bf16::f2u(value) & 0x7fffffffU) > 0x7f800000U) return value;
    }
    return bf16::bf16_round(value);
}

template <bool PreserveNaN>
__device__ __forceinline__ float weighted_bf16(float weight, float projection) {
    return __fmul_rn(weight, rounded_bf16<PreserveNaN>(projection));
}

template <bool Release>
static __global__ __launch_bounds__(kThreads) void gather_kernel(GatherArgs args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Early PDL release (cuda/core/common.cuh pdl_trigger), only in the instance the launcher picks when the successor is a
    // PDL tall expert projection (STRIX_MOE_CUDA_PLAN_TILE=2 / STRIX_MOE_CUDA_NARROW=2): that successor waits for this
    // grid's completion before any read. Bits unchanged.
    if constexpr (Release) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    if (args.failure && *args.failure != 0U) return;
    const auto column = std::size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (column >= args.width) return;
    for (std::size_t row = blockIdx.y; row < args.assignments; row += gridDim.y) {
        const std::size_t token = args.assignment_rows[row];
        const float value = args.input[token * args.input_stride + column];
        args.grouped[row * args.grouped_stride + column] = weight::scalar_float::bf16_encode(value);
    }
}

#if defined(__HIPCC__)
// gather_kernel with row r = token r: the BF16 image of the token rows.
static __global__ __launch_bounds__(kThreads) void token_rows_kernel(GatherArgs args) {
    if (args.failure && *args.failure != 0U) return;
    const auto column = std::size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (column >= args.width) return;
    for (std::size_t row = blockIdx.y; row < args.assignments; row += gridDim.y)
        args.grouped[row * args.grouped_stride + column] =
            weight::scalar_float::bf16_encode(args.input[row * args.input_stride + column]);
}
#endif

// How the combine reads one down operand. Fp32Operand is the FP32 sum itself; ImageOperand (HIP) is the BF16 image of
// the sum with the FP32 sum read whole where it is a NaN: the same operand bits as Fp32Operand for every sum, so the
// product, the adds in plan order and the final round see the same operands in the same order, NaN signs and payloads
// included (a product of two NaNs keeps one of them by operand position: tests/moe_core/combine_image_hip.hip pins it).
struct Fp32Operand {
    using Args = CombineArgs;
    struct State {};
    __device__ __forceinline__ static State begin(const Args&) { return {}; }
    __device__ __forceinline__ static float load(const Args& args, State, std::size_t at) { return args.grouped[at]; }
};

#if defined(__HIPCC__)
struct ImageOperand {
    using Args = CombineImageArgs;
    struct State { unsigned seen; };
    // Uniform: the slow read exists only after a NaN sum was stored.
    __device__ __forceinline__ static State begin(const Args& args) { return {*args.nan_seen}; }
    __device__ __forceinline__ static float load(const Args& args, State state, std::size_t at) {
        const std::uint32_t image = args.grouped[at];
        float projection = weight::scalar_float::u2f(image << 16U);  // bf16_round(x) is bf16_encode(x) << 16
        if (state.seen != 0U && (image & 0x7fffU) > 0x7f80U) projection = args.exact[at];
        return projection;
    }
};
#endif

// Returns the stored value (a per-channel consumer fused after the combine continues from it).
template <class Operand, bool Weighted = true>
__device__ __forceinline__ float combine_column(const typename Operand::Args& args, typename Operand::State state,
                                               std::size_t row, std::size_t column) {
    float sum = 0.0F;
    for (unsigned slot = 0; slot < args.top_k; ++slot) {
        const std::size_t expert_row = args.combine_rows[row * args.top_k + slot];
        const auto offset = expert_row * args.grouped_stride + column;
        if constexpr (Weighted) {
            const float term = weighted_bf16<true>(args.assignment_weights[expert_row], Operand::load(args, state, offset));
            sum = __fadd_rn(sum, term);
        } else {
            sum = __fadd_rn(sum, rounded_bf16<true>(Operand::load(args, state, offset)));
        }
    }
    const float stored = rounded_bf16<true>(sum);
    args.output[row * args.output_stride + column] = stored;
    return stored;
}

// The one combine: failure guard, grid traversal, expert order, weight-first product, adds and final round.
template <class Operand, bool Weighted = true>
static __global__ __launch_bounds__(kThreads) void combine_kernel(typename Operand::Args args) {
    if (args.failure && *args.failure != 0U) return;
    const auto column = std::size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (column >= args.width) return;
    const auto state = Operand::begin(args);
    for (std::size_t row = blockIdx.y; row < args.rows; row += gridDim.y)
        combine_column<Operand, Weighted>(args, state, row, column);
}

// The combine of a decode window with its tail: the thread of a channel combines the window's rows in order (the
// combine_kernel traversal on a grid of one row group, same failure guard), then convolves them
// (core::causal_conv::detail::convolve_channel, the body of the window convolution kernel). A raised failure word
// skips the combine only, as the separate launches do.
template <class Operand, bool Weighted, bool RoundOutput, class Store>
static __global__ __launch_bounds__(kThreads) void combine_window_kernel(
    typename Operand::Args args, core::ShortConvolution plan, core::causal_conv::Args window,
    core::causal_conv::TapedStore<Store> store) {
    const auto column = std::size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (column >= args.width) return;
    if (!(args.failure && *args.failure != 0U)) {
        const auto state = Operand::begin(args);
        for (std::size_t row = 0; row < args.rows; ++row) combine_column<Operand, Weighted>(args, state, row, column);
    }
    core::causal_conv::detail::convolve_channel<false, true, RoundOutput, false, core::causal_conv::OrderedOps>(
        plan, window, 0U, column, 0U, 1U, store);
}

}  // namespace detail

// combine() of a decode window followed, in the same launch, by its window tail (CombineWindowTail). The stored bytes
// are those of combine(), the tape copy, the window convolution with its history commit and the residual add as
// separate launches. Not admitted (combine_window_admits): detail::invalid, nothing enqueued.
// Weighted = false (FAST class, lever moe-route-fold): the down rows arrive weighted, the combine adds them.
template <bool Weighted = true>
inline detail::Error combine_window(const CombineArgs& args, const CombineWindowTail& tail, detail::Stream stream) {
    if (!combine_window_admits(args, tail)) return detail::invalid;
    const auto shape = row_launch(args.width, 1U);
    const core::causal_conv::Args window{args.rows, args.output, tail.taps, nullptr, tail.history, tail.output};
    const auto launch = [&]<bool RoundOutput, class Store>(Store store) {
        detail::combine_window_kernel<detail::Fp32Operand, Weighted, RoundOutput, Store>
            <<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(
                args, tail.plan, window, core::causal_conv::TapedStore<Store>{store, args.output, tail.tape});
        return detail::launch_error();
    };
    const auto rounded = [&]<class Store>(Store store) {
        return tail.round_convolution ? launch.template operator()<true>(store)
                                      : launch.template operator()<false>(store);
    };
    using core::causal_conv::ResidualStore;
    if (!tail.residual) return rounded(core::causal_conv::detail::StoreOutput{});
    if (tail.convolution_first)
        return tail.round_sum ? rounded(ResidualStore<true, true>{tail.residual})
                              : rounded(ResidualStore<true, false>{tail.residual});
    return tail.round_sum ? rounded(ResidualStore<false, true>{tail.residual})
                          : rounded(ResidualStore<false, false>{tail.residual});
}

// The validated grouping plan supplies assignment_rows and an optional
// asynchronous failure word. Keep buffers disjoint and live through the stream.
inline detail::Error gather(const GatherArgs& args, detail::Stream stream) {
    if (args.assignments == 0U) return detail::success;
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!args.input || !args.assignment_rows || !args.grouped || args.width == 0U ||
        args.input_stride < args.width || args.grouped_stride < args.width ||
        args.assignments > max_elements / args.input_stride ||
        args.assignments > max_elements / args.grouped_stride) return detail::invalid;
    const auto shape = row_launch(args.width, args.assignments);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (args.release_dependents) {
        detail::gather_kernel<true><<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(args);
        return detail::launch_error();
    }
#endif
    detail::gather_kernel<false><<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(args);
    return detail::launch_error();
}

#if defined(__HIPCC__)
// The BF16 image of `assignments` token rows (assignment_rows unused): row r holds bf16_encode of token r, the value
// gather() would copy to every assignment of token r. For a grouped GEMM that reads its input rows through the
// assignment map (grouped_microscaled::IndirectArgs) instead of a gathered copy.
inline detail::Error token_rows(const GatherArgs& args, detail::Stream stream) {
    if (args.assignments == 0U) return detail::success;
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!args.input || !args.grouped || args.width == 0U || args.input_stride < args.width ||
        args.grouped_stride < args.width || args.assignments > max_elements / args.input_stride ||
        args.assignments > max_elements / args.grouped_stride) return detail::invalid;
    const auto shape = row_launch(args.width, args.assignments);
    detail::token_rows_kernel<<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(args);
    return detail::launch_error();
}
#endif

// The plan keeps the route's original FP32 weights and orders its combine
// by expert ID. Round each down operand to BF16, accumulate separate FP32
// products and adds in plan order, and round the final output once to BF16.
template <bool Weighted>
inline detail::Error combine_down(const CombineArgs& args, detail::Stream stream) {
    if (args.rows == 0U) return detail::success;
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!args.grouped || !args.combine_rows || (Weighted && !args.assignment_weights) || !args.output ||
        args.top_k == 0U || args.width == 0U || args.grouped_stride < args.width || args.output_stride < args.width ||
        args.rows > std::numeric_limits<std::uint32_t>::max() / args.top_k ||
        args.rows > max_elements / args.top_k / args.grouped_stride ||
        args.rows > max_elements / args.output_stride) return detail::invalid;
    const auto shape = row_launch(args.width, args.rows);
    detail::combine_kernel<detail::Fp32Operand, Weighted><<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(args);
    return detail::launch_error();
}

inline detail::Error combine(const CombineArgs& args, detail::Stream stream) {
    return combine_down<true>(args, stream);
}

#if defined(__HIPCC__)
// combine() reading the BF16 image of the down rows: the same output bits for every down sum (see
// ImageOperand). The caller's down launches store through core::f16_tile_gemm::Bf16NanExactStore on this stream.
template <bool Weighted>
inline detail::Error combine_down_image(const CombineImageArgs& args, detail::Stream stream) {
    if (args.rows == 0U) return detail::success;
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!args.grouped || !args.exact || !args.nan_seen || !args.combine_rows || (Weighted && !args.assignment_weights) ||
        !args.output || args.top_k == 0U || args.width == 0U || args.grouped_stride < args.width ||
        args.output_stride < args.width || args.rows > std::numeric_limits<std::uint32_t>::max() / args.top_k ||
        args.rows > max_elements / args.top_k / args.grouped_stride ||
        args.rows > max_elements / args.output_stride) return detail::invalid;
    const auto shape = row_launch(args.width, args.rows);
    detail::combine_kernel<detail::ImageOperand, Weighted><<<shape.grid<dim3>(), shape.block<dim3>(), shape.shared_bytes, stream>>>(args);
    return detail::launch_error();
}

inline detail::Error combine_image(const CombineImageArgs& args, detail::Stream stream) {
    return combine_down_image<true>(args, stream);
}
#endif
#endif

}  // namespace strix::moe_core::grouped_rows
