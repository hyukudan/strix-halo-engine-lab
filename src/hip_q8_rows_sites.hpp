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

// Plain Q8_0 rows with prequantized contiguous A8 inputs and a byte stride for weights.
struct LinearBlockA8 {
    unsigned width, count, rows;
    std::uint64_t row_bytes;
    unsigned per_group, x_stride, out_stride;
    static constexpr unsigned first = 0, k_offset = 0, block_bytes = 34;
    static constexpr bool accumulate = false, lane_zero = true;
    static constexpr const unsigned* table = nullptr;
    __device__ static auto stride(const LinearBlockA8& v) { return v.row_bytes; }
    __device__ static auto load(const std::uint8_t* row, unsigned g, const unsigned*) { return block_a8::load_q8(row, g); }
    __device__ static float scale(unsigned short d) { return __half2float(__ushort_as_half(d)); }
};

template <unsigned R>
__global__ __launch_bounds__(kThreads) void linear_block_a8_kernel(const std::uint8_t* weights, std::uint64_t row_bytes,
    unsigned width, unsigned outputs, const std::int8_t* codes, const float* deltas, unsigned rows, float* out) {
    const LinearBlockA8 v{width, outputs, rows, row_bytes, outputs, width, outputs};
    block_a8::direct<R, 1, LinearBlockA8>(v, weights, codes, deltas, out, blockIdx.x);
}

struct StockQ8Arithmetic {
    // fma is the fused single-rounding v_fmac_f32 of the R1 kernel, so 4- and 8-row windows of FP32 inputs take the
    // shared 4 x 4 VOPD coefficient kernels (hip_q8_rows_gemv.hpp launch) like every other fused site: same chains and
    // trees, the bits of LinearF32 on each row.
    static constexpr bool fused_fma = true;
    static constexpr bool tree_upper_src0 = false;
    __device__ static float coefficient(unsigned scale, std::int8_t code) {
        return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(scale))) * static_cast<float>(code);
    }
    __device__ static void fma(float& acc, float c, float x) { acc = __builtin_fmaf(c, x, acc); }
    __device__ static float add(float lower, float upper) {
#if defined(__HIP_DEVICE_COMPILE__)
        float result;
        asm("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(lower), "v"(upper));
        return result;
#else
        return lower + upper;
#endif
    }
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
    static constexpr bool allow_lane = false;  // read Q8_0 in-place (no repacked residency cache / graph capture repack)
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

// Maximum rows per stock Q8_0 projection launch (32 default; 16 or 8 rolls back to narrower windows via
// STRIX_Q8_ROWS_WINDOW_MAX). Windows of 16 and 32 rows use the shared wide kernels reading Q8_0 weights once per
// window with 0-ULP parity against 1-row and 8-row launches. When any segment has a registered IU4 or Q6P32 copy
// (or IU4 calibration tap is active), windows stay <= 8 rows so those copy paths remain active.
inline constexpr std::uint32_t kWideWindowRows = 32U;

inline std::uint32_t q8_window_max_rows() {
    static const std::uint32_t max_rows = [] {
        const auto v = strix::envcfg::number<unsigned>("STRIX_Q8_ROWS_WINDOW_MAX", kWideWindowRows,
                                                       decode::kQ8WindowRows, kWideWindowRows);
        if (v != 8U && v != 16U && v != 32U)
            throw std::invalid_argument("STRIX_Q8_ROWS_WINDOW_MAX=" + std::to_string(v) + ": expected 8, 16 or 32");
        return static_cast<std::uint32_t>(v);
    }();
    return max_rows;
}

inline bool q8_wide_window_admitted(const std::uint8_t* w, std::uint32_t outputs, std::uint32_t width) {
    if (q6p::iu4::tap_active()) return false;
    if (q6p::iu4::count() && !q6p::iu4::suspended() && q6p::iu4::find_rows(w)) return false;
    if (q6p::registered_count() && q6p::find_q6p32_slice(w, outputs, width, false)) return false;
    return true;
}

template <class Run>
inline void for_q8_site_windows(std::uint32_t rows, std::uint32_t max_window, Run&& run) {
    std::uint32_t first = 0U;
    if (max_window >= 32U) {
        while (rows - first >= 32U) {
            run.template operator()<32U>(first);
            first += 32U;
        }
    }
    if (max_window >= 16U) {
        while (rows - first >= 16U) {
            run.template operator()<16U>(first);
            first += 16U;
        }
    }
    while (rows - first >= decode::kQ8WindowRows) {
        run.template operator()<decode::kQ8WindowRows>(first);
        first += decode::kQ8WindowRows;
    }
    switch (rows - first) {
    case 1U: run.template operator()<1U>(first); break;
    case 2U: run.template operator()<2U>(first); break;
    case 3U: run.template operator()<3U>(first); break;
    case 4U: run.template operator()<4U>(first); break;
    case 5U: run.template operator()<5U>(first); break;
    case 6U: run.template operator()<6U>(first); break;
    case 7U: run.template operator()<7U>(first); break;
    default: break;
    }
}

// Tight FP32 rows, including packed batches wider than a stock Q8 site. Each
// window reuses the same weights, bias, reduction order and store epilogue.
inline void launch_linear_rows_f32(const std::uint8_t* w, std::uint32_t width, std::uint32_t outputs,
                                   const float* x, float* y, std::uint32_t rows, bool round,
                                   const float* bias, hipStream_t stream) {
    const std::uint32_t max_window =
        (rows >= 16U && q8_wide_window_admitted(w, outputs, width)) ? q8_window_max_rows() : decode::kQ8WindowRows;
    for_q8_site_windows(rows, max_window, [&]<unsigned R>(std::uint32_t first_row) {
        const float* xr = x + std::size_t{first_row} * width;
        float* yr = y + std::size_t{first_row} * outputs;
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
    static constexpr unsigned turbo_group = kIu4AnyCopy;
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
    static constexpr unsigned turbo_group = kIu4AnyCopy;
    using Input = float;
    static constexpr unsigned rows = R;
    static constexpr bool allow_lane = false;  // read Q8_0 in-place (no repacked residency cache / graph capture repack)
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

// Same-input Q8_0 projection group over tight FP32 rows, chunked in <= q8_window_max_rows() windows.
inline void launch_linear_group_rows_f32(std::span<const LinearGroupSegment> parts, std::uint32_t width,
                                         const float* x, std::uint32_t rows, hipStream_t stream) {
    if (parts.empty() || parts.size() > kMaxSegments || rows == 0U) return;
    bool wide_ok = rows >= 16U;
    if (wide_ok) {
        for (const auto& p : parts) {
            if (!q8_wide_window_admitted(p.weights, p.outputs, width)) {
                wide_ok = false;
                break;
            }
        }
    }
    const std::uint32_t max_window = wide_ok ? q8_window_max_rows() : decode::kQ8WindowRows;
    for_q8_site_windows(rows, max_window, [&]<unsigned R>(std::uint32_t first_row) {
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
    });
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
// q8_window_max_rows() (32/16/8) rows, so a verify or cohort window reads the head weights once instead of once per row.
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
    for_q8_site_windows(rows, q8_window_max_rows(), [&]<unsigned R>(std::uint32_t first_row) {
        const float* xr = x + std::size_t{first_row} * x_row;
        float* yr = y + std::size_t{first_row} * y_row;
        if constexpr (R == 1U) launch_heads_f32(w, heads, width, head_outputs, xr, x_stride, yr, y_stride, s);
        else launch_heads_window_f32<R>(w, heads, width, head_outputs, xr, x_stride, x_row, yr, y_stride, y_row, s);
    });
}

}  // namespace strix::q8_rows
