#pragma once
// Bind the expert-major row-image plan to the shared rotated IU4 GEMM.
#include "moe_core/grouped_iu4a4_contract.hpp"
#include "moe_core/grouped_row_image.hpp"

namespace strix::moe_core::grouped_row_iu4 {

namespace i4 = grouped_iu4a4;
using grouped_row_image::Side;
using grouped_row_image::Plan;
inline constexpr char kIdentity[] = "grouped-iu4a4-rot-mxfp4-rows-v1";

enum class Route : std::uint8_t { sweep, bf16, iu4 };

[[nodiscard]] constexpr Route select(bool iu4_image, bool bf16_tile, bool force_sweep, std::uint64_t assignments, unsigned experts) {
    if (force_sweep || !grouped_row_image::use_grouped_tile(iu4_image || bf16_tile, assignments, experts)) return Route::sweep;
    return iu4_image ? Route::iu4 : Route::bf16;
}

[[nodiscard]] inline bool supported(unsigned input, unsigned output) {
    return i4::supported(input, output, false) && input <= i4::kMaxRowInputs;
}

[[nodiscard]] constexpr std::size_t workspace_bytes(unsigned rows, unsigned input) {
    return i4::act_image_bytes(rows, input);
}

}  // namespace strix::moe_core::grouped_row_iu4

#if defined(__HIPCC__)
#include "core/iu4a4_dense.hpp"
#include "core/mxfp4_rows_operand.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/lowprec/capability.hpp"

#include <array>
#include <span>

namespace strix::moe_core::grouped_row_iu4 {

namespace dense = core::iu4a4_dense;

inline bool device_supported() {
    const auto& device = hip::arch::detail::current_device_caps();
    return device.rdna3_refusal.empty() &&
           lowprec::capabilities(lowprec::device_for_gfx(device.arch)).supports(lowprec::MatrixClass::iu4);
}

// FP32 value of input k of one MXFP4 row image (17-byte blocks: E8M0 scale, 16 code bytes): the BF16 operand value the
// decoder gives, widened. The one element decode of the requantiser source and of the streamed encoder.
__device__ __forceinline__ float mxfp4_element(const std::uint8_t* row, unsigned k) {
    const auto* packed = row + k / 32U * 17U;
    const auto code = (static_cast<unsigned>(packed[1U + k % 32U / 2U]) >> (4U * (k & 1U))) & 15U;
    const auto bits = core::Mxfp4RowsOperand::weight_bf16(code, weight::scalar_float::e8m0(packed[0]));
    return weight::scalar_float::u2f(bits << 16U);
}

// Load-time requantiser source (dense::enqueue_requantise_source): the step search under `rule` runs here, once.
struct Mxfp4Source {
    core::Mxfp4RowsOperand matrix;
    i4::rot::WeightRule rule = i4::rot::WeightRule::amax;
    __device__ __forceinline__ float requantise(unsigned column, unsigned block, unsigned outputs, auto dst) const {
        const std::uint8_t* row = matrix.rows + std::size_t{column} * matrix.row_bytes;
        const auto value = [&](unsigned i) { return mxfp4_element(row, block * i4::rot::kBlock + i); };
        return i4::rot::requantise_values(value, block, column, outputs, dst, rule);
    }
};

// Per-pass encoder source (grouped_iu4a4_csr::hip::enqueue_stream_matrix): column(e, col, b) = a functor f(i) = input
// b * 128 + i of row `col` of expert e (one output per row; no pairing, no folds), the same element decode as
// Mxfp4Source. experts: device table of the experts' row images.
struct Mxfp4StreamSource {
    struct Column {
        const std::uint8_t* row;
        unsigned base;
        __device__ __forceinline__ float operator()(unsigned i) const { return mxfp4_element(row, base + i); }
    };
    const std::uint8_t* const* experts;
    std::size_t row_bytes;
    __device__ __forceinline__ Column column(unsigned e, unsigned col, unsigned b) const {
        return {experts[e] + std::size_t{col} * row_bytes, b * i4::rot::kBlock};
    }
};

// Layer scratch of the streamed image: the codes of the projections (gate, up, down), 256-byte aligned each. down = false:
// gate and up only.
struct StreamScratch {
    std::array<std::size_t, 3> offset{};
    std::size_t bytes = 0;
};
[[nodiscard]] constexpr StreamScratch stream_scratch(unsigned experts, unsigned latent, unsigned width, bool down) {
    StreamScratch l{};
    for (unsigned m = 0; m < (down ? 3U : 2U); ++m) {
        l.offset[m] = l.bytes;
        l.bytes += i4::align256(experts * i4::image_code_bytes(m == 2U ? width : latent, m == 2U ? latent : width));
    }
    return l;
}

// Load time: the resident step table of one projection (steps: experts * image_step_floats(inputs, outputs) floats) from
// the checkpoint experts under the policy's weight rule. The codes the requantiser writes go to `codes` (a throwaway
// region of the layer scratch, experts * image_code_bytes); the per-pass encode below reproduces them bitwise.
inline hipError_t prepare_steps_mxfp4(std::uint8_t* codes, float* steps, std::span<const std::uint8_t* const> experts,
                                      unsigned inputs, unsigned outputs, i4::rot::WeightRule rule, hipStream_t stream) {
    if (!supported(inputs, outputs) || !codes || !steps) return hipErrorInvalidValue;
    const auto cb = i4::image_code_bytes(inputs, outputs);
    const auto sf = i4::image_step_floats(inputs, outputs);
    for (std::size_t e = 0; e < experts.size(); ++e) {
        const Mxfp4Source source{{experts[e], core::Mxfp4RowsOperand::row_image_bytes(inputs)}, rule};
        dense::enqueue_requantise_source(source, inputs, outputs, codes + e * cb, steps + e * sf, stream);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

// Per pass: the 4-bit codes of one projection, encoded at its resident steps into `codes` (experts * image_code_bytes).
// table: device table of the experts' row images.
inline hipError_t stream_codes_mxfp4(std::uint8_t* codes, const float* steps, const std::uint8_t* const* table, unsigned experts,
                                     unsigned inputs, unsigned outputs, hipStream_t stream) {
    if (!supported(inputs, outputs) || !table) return hipErrorInvalidValue;
    return grouped_iu4a4_csr::hip::enqueue_stream_matrix(
        Mxfp4StreamSource{table, core::Mxfp4RowsOperand::row_image_bytes(inputs)}, experts, inputs, outputs, codes, steps, stream);
}

struct Projection {
    i4::ExpertImage weights;
    float* output;
};

template <Side S>
struct TileSource {
    grouped_row_image::Plan plan;
    Projection projection;
    unsigned input, output, top_k, cap;

    __device__ __forceinline__ bool active(unsigned tile) const { return tile < *plan.tile_count; }
    __device__ __forceinline__ dense::GroupCta bind(unsigned tile) const {
        const unsigned e = plan.experts[tile], first = plan.begins[tile], left = plan.offsets[e + 1U] - first;
        const auto& image = projection.weights;
        const dense::Weights w{image.codes + std::size_t{e} * image.code_bytes, image.steps + std::size_t{e} * image.step_floats,
                               input, output};
        if constexpr (S == Side::gather)
            return {w, plan.rows, first, min(left, cap), projection.output + std::size_t{first} * output, output, nullptr};
        else
            return {w, nullptr, first, min(left, cap), projection.output, output, nullptr};
    }

    __device__ __forceinline__ std::size_t output_row(const dense::GroupCta& tile, unsigned r) const requires (S == Side::scatter) {
        return std::size_t{plan.rows[tile.first + r]} * top_k + plan.slots[tile.first + r];
    }
};

struct Bf16Out : dense::PlainOut {
    __device__ __forceinline__ float round(float value) const { return weight::scalar_float::bf16_round(value); }
};

template <Side S>
inline hipError_t launch(const float* x, unsigned rows, unsigned input, unsigned output, const Plan& plan, unsigned top_k,
                         unsigned cap, unsigned tiles, unsigned max_tile_rows, std::span<const Projection> projections,
                         std::uint8_t* workspace, hipStream_t stream) {
    if (!x || !workspace || rows == 0U || !supported(input, output) || !plan.tile_count ||
        !dense::grouped_supported(input, output, false, tiles, max_tile_rows))
        return hipErrorInvalidValue;
    const auto code_bytes = i4::align256(dense::act_code_bytes(rows, input));
    const auto scale_bytes = i4::align256(dense::act_u_bytes(rows, input));
    const dense::Act act{workspace, reinterpret_cast<std::uint32_t*>(workspace + code_bytes),
                         reinterpret_cast<float*>(workspace + code_bytes + scale_bytes), rows, input};
    dense::enqueue_quantise_rows(x, input, act, stream);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    for (const auto& projection : projections) {
        const TileSource<S> source{plan, projection, input, output, top_k, cap};
        dense::enqueue_grouped_gemm(source, tiles, max_tile_rows, output, act, stream, Bf16Out{});
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

}  // namespace strix::moe_core::grouped_row_iu4
#endif
