#pragma once
// Stock Q8_0 Linear sites of the shared q8_rows direct form (hip_q8_rows_gemv.hpp): FP16 scale x int8 code coefficients,
// FMA accumulation, FP32 input and output. A binding fills a site and launches it; the kernel is the shared one.
// - LinearF32: one input row; optional stored output (round = true): the shared glu::epilogue<bf16> (one rounding of
//   dot + bias) applied in the store, the same device function on the same FP32 value as a separate epilogue launch.
// - LinearRowsF32<R>: the R-row window of LinearF32 (out[r * outputs + o]); R = 4 / 8 run the VOPD coefficient kernels.
// - LinearGroupF32: up to kMaxSegments same-input LinearF32 projections in one launch, per-segment output and epilogue.
// - LinearGroupRowsF32<R>: the R-row window of LinearGroupF32 (out[m][r * out_stride[m] + i]); R = 4 / 6 / 7 / 8 run
//   the VOPD coefficient kernels.
// - LinearF32 / LinearRowsF32 read a registered IU4 g64 copy of their weights when the process registered one
//   (hip_q8_rows_iu4.hpp, q6p::iu4): the binding that registers copies chooses the tensors; without copies they are Q8_0.
// - HeadsF32: H per-head GEMVs in ONE launch (strix/decode_head_rows.hpp head rows), out[(o / head_outputs) * out_stride
//   + o % head_outputs]; e.g. MLA absorb of K_b / V_b.
// Home: shared (HIP kernel sites beside the q8_rows core). Bound by: bindings with stock Q8_0 projections and MLA absorb.
#include "hip_q8_rows_gemv.hpp"
#include "ops/glu/glu.hpp"
#include "strix/decode_head_rows.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace strix::q8_rows {

struct StockQ8Arithmetic {
    // fma is the fused single-rounding v_fmac_f32 of the R1 kernel, so 4- and 8-row windows of FP32 inputs take the
    // shared 4 x 4 VOPD coefficient kernels (hip_q8_rows_gemv.hpp launch) like every other fused site: same chains and
    // trees, the bits of LinearF32 on each row.
    static constexpr bool fused_fma = true;
    __device__ static float coefficient(unsigned scale, std::int8_t code) {
        return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(scale))) * static_cast<float>(code);
    }
    __device__ static void fma(float& acc, float c, float x) { acc = __builtin_fmaf(c, x, acc); }
    __device__ static float add(float lower, float upper) { return lower + upper; }
};

struct HeadsF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = 1U;
    static constexpr bool head_input = true;
    const void* input[1];
    Segments segments;
    std::uint32_t width, outputs, head_outputs, input_stride, out_stride;
    float* out;
    __device__ void store(std::uint32_t o, unsigned, float value) const {
        out[std::size_t{o / head_outputs} * out_stride + o % head_outputs] = value;
    }
};

struct LinearF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = 1U;
    static constexpr unsigned turbo_group = kIu4AnyCopy;  // a registered IU4 copy of the weights (q8_rows/iu4)
    const void* input[1];
    Segments segments;
    std::uint32_t width, outputs;
    float* out;
    const float* bias = nullptr;
    bool round = false;
    __device__ void store(std::uint32_t o, unsigned, float value) const {
        out[o] = round ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias, bias ? o : 0U) : value;
    }
};

// LinearF32 over R input rows in one launch (verify windows): row r reads input[r] and stores out[r * outputs + o] with
// the same optional epilogue; each (output, row) value has the bits of LinearF32 on that row.
template <unsigned R>
struct LinearRowsF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = R;
    static constexpr unsigned turbo_group = kIu4AnyCopy;  // rows <= 8: the copy LinearF32 reads, same bits per row
    const void* input[R];
    Segments segments;
    std::uint32_t width, outputs;
    float* out;
    const float* bias = nullptr;
    bool round = false;
    __device__ void store(std::uint32_t o, unsigned r, float value) const {
        out[std::size_t{r} * outputs + o] = round ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias, bias ? o : 0U) : value;
    }
};

// Tight FP32 rows, including packed batches wider than a stock Q8 site. Each
// window reuses the same weights, bias, reduction order and store epilogue.
inline void launch_linear_rows_f32(const std::uint8_t* w, std::uint32_t width, std::uint32_t outputs,
                                   const float* x, float* y, std::uint32_t rows, bool round,
                                   const float* bias, hipStream_t stream) {
    decode::for_q8_windows(rows, x, width, y, outputs, [&]<unsigned R>(const float* xr, float* yr) {
        std::conditional_t<R == 1U, LinearF32, LinearRowsF32<R>> site{};
        for (unsigned r = 0; r < R; ++r) site.input[r] = xr + std::size_t{r} * width;
        site.segments = segments({{w, outputs}});
        site.width = width;
        site.outputs = outputs;
        site.out = yr;
        site.bias = bias;
        site.round = round;
        launch(site, false, stream);
    });
}

// LinearF32 over up to kMaxSegments Q8_0 weights that read the same FP32 row, in one launch (narrow same-input decode
// projections ride one full grid instead of several under-filled ones). Segment m covers the outputs
// [segments.first[m], segments.first[m + 1]) and stores output i of its own at out[m][i] with its own epilogue. The
// arithmetic, rows and traits are LinearF32's, so the launcher takes the same kernel form and every output has the bits of
// LinearF32 on its own segment. Segment sizes that are multiples of 4 keep each wave's outputs inside one segment.
struct LinearGroupF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = 1U;
    const void* input[1];
    Segments segments;
    std::uint32_t width, outputs;
    float* out[kMaxSegments];
    const float* bias[kMaxSegments];
    bool round[kMaxSegments];
    __device__ void store(std::uint32_t o, unsigned, float value) const {
        unsigned m = 0;
        while (m + 1U < segments.count && o >= segments.first[m + 1U]) ++m;
        const std::uint32_t i = o - segments.first[m];
        out[m][i] = round[m] ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias[m], bias[m] ? i : 0U) : value;
    }
};

// LinearGroupF32 over R input rows in one launch (verify windows): row r reads input[r] and segment m stores
// out[m][r * out_stride[m] + i] with its own epilogue. Every (output, row) value has the bits of LinearRowsF32<R>
// (and LinearF32) on that segment.
template <unsigned R>
struct LinearGroupRowsF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = R;
    const void* input[R];
    Segments segments;
    std::uint32_t width, outputs;
    float* out[kMaxSegments];
    std::uint32_t out_stride[kMaxSegments];
    const float* bias[kMaxSegments];
    bool round[kMaxSegments];
    __device__ void store(std::uint32_t o, unsigned r, float value) const {
        unsigned m = 0;
        while (m + 1U < segments.count && o >= segments.first[m + 1U]) ++m;
        const std::uint32_t i = o - segments.first[m];
        out[m][std::size_t{r} * out_stride[m] + i] =
            round[m] ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias[m], bias[m] ? i : 0U) : value;
    }
};

struct LinearGroupSegment {
    const std::uint8_t* weights = nullptr;
    std::uint32_t outputs = 0;
    float* out = nullptr;
    std::uint32_t out_stride = 0;
    const float* bias = nullptr;
    bool round = true;
};

// Same-input Q8_0 projection group over tight FP32 rows, chunked in <= kQ8WindowRows windows.
inline void launch_linear_group_rows_f32(std::span<const LinearGroupSegment> parts, std::uint32_t width,
                                         const float* x, std::uint32_t rows, hipStream_t stream) {
    if (parts.empty() || parts.size() > kMaxSegments || rows == 0U) return;
    std::uint32_t first_row = 0U;
    const auto launch_window = [&]<unsigned R>() {
        if constexpr (R == 1U) {
            LinearGroupF32 site{};
            site.input[0] = x + std::size_t{first_row} * width;
            site.width = width;
            site.outputs = 0U;
            for (const auto& p : parts) {
                const auto m = site.segments.count++;
                const auto stride = p.out_stride ? p.out_stride : p.outputs;
                site.segments.weights[m] = p.weights;
                site.segments.first[m + 1U] = site.segments.first[m] + p.outputs;
                site.out[m] = p.out + std::size_t{first_row} * stride;
                site.bias[m] = p.bias;
                site.round[m] = p.round;
                site.outputs += p.outputs;
            }
            launch(site, false, stream);
        } else {
            LinearGroupRowsF32<R> site{};
            for (unsigned r = 0; r < R; ++r) site.input[r] = x + std::size_t{first_row + r} * width;
            site.width = width;
            site.outputs = 0U;
            for (const auto& p : parts) {
                const auto m = site.segments.count++;
                const auto stride = p.out_stride ? p.out_stride : p.outputs;
                site.segments.weights[m] = p.weights;
                site.segments.first[m + 1U] = site.segments.first[m] + p.outputs;
                site.out[m] = p.out + std::size_t{first_row} * stride;
                site.out_stride[m] = stride;
                site.bias[m] = p.bias;
                site.round[m] = p.round;
                site.outputs += p.outputs;
            }
            launch(site, false, stream);
        }
    };
    while (rows - first_row >= decode::kQ8WindowRows) {
        launch_window.template operator()<decode::kQ8WindowRows>();
        first_row += decode::kQ8WindowRows;
    }
    switch (rows - first_row) {
    case 1U: launch_window.template operator()<1U>(); break;
    case 2U: launch_window.template operator()<2U>(); break;
    case 3U: launch_window.template operator()<3U>(); break;
    case 4U: launch_window.template operator()<4U>(); break;
    case 5U: launch_window.template operator()<5U>(); break;
    case 6U: launch_window.template operator()<6U>(); break;
    case 7U: launch_window.template operator()<7U>(); break;
    default: break;
    }
}

// HeadsF32 over R input rows in one launch (R <= 8 on the shared heads kernel: verify windows of MLA absorb projections):
// row r reads input[r] (head h at + h * input_stride) and stores at out + r * row_stride + head * out_stride + o; each
// (output, row) value has the bits of HeadsF32 on that row.
template <unsigned R>
struct HeadsRowsF32 : StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = R;
    static constexpr bool head_input = true;
    const void* input[R];
    Segments segments;
    std::uint32_t width, outputs, head_outputs, input_stride, out_stride;
    std::size_t row_stride;
    float* out;
    __device__ void store(std::uint32_t o, unsigned r, float value) const {
        out[r * row_stride + std::size_t{o / head_outputs} * out_stride + o % head_outputs] = value;
    }
};

// H heads of head_outputs rows each, stored consecutively in w (Q8_0, width inputs per row); head h reads x + h * x_stride.
inline void launch_heads_f32(const std::uint8_t* w, std::uint32_t heads, std::uint32_t width, std::uint32_t head_outputs,
                             const float* x, std::uint32_t x_stride, float* y, std::uint32_t y_stride, hipStream_t s) {
    HeadsF32 site{};
    site.input[0] = x;
    site.segments = segments({{w, heads * head_outputs}});
    site.width = width;
    site.outputs = heads * head_outputs;
    site.head_outputs = head_outputs;
    site.input_stride = x_stride;
    site.out_stride = y_stride;
    site.out = y;
    launch_heads(site, s);
}

// launch_heads_f32 over `rows` input rows (row r: x + r * x_row in, y + r * y_row out): ONE launch per window of up to
// kHeadRowsMax rows, so a verify window reads the head weights once instead of once per row (or per pair of rows).
// Every (output, row) value has the bits of launch_heads_f32 on that row (launch_heads).
inline constexpr std::uint32_t kHeadRowsMax = decode::kQ8WindowRows;
template <unsigned R>
void launch_heads_window_f32(const std::uint8_t* w, std::uint32_t heads, std::uint32_t width, std::uint32_t head_outputs,
                             const float* x, std::uint32_t x_stride, std::size_t x_row, float* y, std::uint32_t y_stride,
                             std::size_t y_row, hipStream_t s) {
    HeadsRowsF32<R> site{};
    for (unsigned r = 0; r < R; ++r) site.input[r] = x + r * x_row;
    site.segments = segments({{w, heads * head_outputs}});
    site.width = width;
    site.outputs = heads * head_outputs;
    site.head_outputs = head_outputs;
    site.input_stride = x_stride;
    site.out_stride = y_stride;
    site.row_stride = y_row;
    site.out = y;
    launch_heads(site, s);
}
inline void launch_heads_rows_f32(const std::uint8_t* w, std::uint32_t heads, std::uint32_t width, std::uint32_t head_outputs,
                                  const float* x, std::uint32_t x_stride, std::size_t x_row, float* y, std::uint32_t y_stride,
                                  std::size_t y_row, std::uint32_t rows, hipStream_t s) {
    decode::for_q8_windows(rows, x, x_row, y, y_row, [&]<unsigned R>(const float* xr, float* yr) {
        if constexpr (R == 1U) launch_heads_f32(w, heads, width, head_outputs, xr, x_stride, yr, y_stride, s);
        else launch_heads_window_f32<R>(w, heads, width, head_outputs, xr, x_stride, x_row, yr, y_stride, y_row, s);
    });
}

}  // namespace strix::q8_rows
