#pragma once

// Shared HIP routed-expert view descriptors and launch declarations.
// Extracted from strix/hip_ds41_formats.hpp so shared MoE / tier headers and
// tests do not depend on a model-named header. Namespace strix::ds41 is kept
// verbatim for ABI and source compatibility.

#include "strix/weight/decoder_format.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::ds41 {

using WeightFormat = ::strix::weight::DecoderFormat;

// Each weight pointer already includes its part offset. A null table selects
// the contiguous bank. Device-gated tables publish one entry per logical id.
struct ResidentRoutesView {
    bool operator==(const ResidentRoutesView&) const = default;
    const std::int32_t* slot_of = nullptr;
    const std::uint32_t* unit_base = nullptr;
    const std::uint32_t* abort = nullptr;
    std::uint32_t* absent_err = nullptr;
    std::uint64_t slot_stride = 0;
    std::uint32_t layer = 0, guard = 0;
    // Snapshot once before the wait. The two launches partition the same
    // routes even when a cold slot becomes ready between projections.
    const std::uint8_t* ready = nullptr;
    bool hits = false;
    bool frozen = false;
#if defined(__HIPCC__)
    template<WeightFormat Format>
    __device__ inline std::uint64_t offset(std::uint32_t expert, std::uint64_t stride) const {
        if constexpr (Format == WeightFormat::mxfp4) {
            if (slot_of) {
                if (abort && *static_cast<const volatile std::uint32_t*>(abort)) return guard * slot_stride;
                const auto base = unit_base ? unit_base[layer] : 0U;
                if (unit_base && expert >= unit_base[layer + 1U] - base) return guard * slot_stride;
                const auto slot = frozen ? slot_of[base + expert]
                                         : static_cast<const volatile std::int32_t*>(slot_of)[base + expert];
                if (slot >= 0) return static_cast<std::uint32_t>(slot) * slot_stride;
                if (absent_err) __atomic_fetch_or(absent_err, 1U, __ATOMIC_RELAXED);
                return guard * slot_stride;
            }
        }
        return expert * stride;
    }
#endif
};

// Window routes in device memory (WindowRoutes): expert slot j = blockIdx.y owns entries
// begins[j] .. begins[j + 1]; entry i reads activation row inputs[i] and writes output row outputs[i].
// max_rows bounds the entries of any expert (1..16), or with device routes the entries staged at a time.
struct RoutesView {
    bool operator==(const RoutesView&) const = default;
    const std::uint32_t* experts = nullptr;
    const std::uint32_t* begins = nullptr;
    const std::uint32_t* inputs = nullptr;
    const std::uint32_t* outputs = nullptr;
    std::uint32_t expert_count = 0;
    std::uint32_t max_rows = 0;
    // Routes built on the device: counts[0] is the expert count (expert_count is then an upper bound
    // used for the launch, max_rows the entries staged at a time; experts with more are done in parts).
    const std::uint32_t* counts = nullptr;
};

// out[outputs[i] * outputs_per_row + o] = row o of expert experts[j] times activation row inputs[i]
// (the declared product), e.g. the down projection writing every (row, slot)'s unweighted vector.
struct RoutesProductView {
    bool operator==(const RoutesProductView&) const = default;
    const void* weights = nullptr;
    std::uint64_t expert_stride_bytes = 0;
    std::uint64_t row_bytes = 0;
    std::uint32_t width = 0;
    std::uint32_t outputs = 0;
    RoutesView routes;
    const std::int8_t* codes = nullptr;
    const float* deltas = nullptr;
    float* out = nullptr;
    std::uint32_t table[4] = {0, 0, 0, 0};  // WeightFormat::cb4: the 16-entry int8 table
    ResidentRoutesView resident{};
};

// Fused gate/up (IQ2_XXS or MXFP4) with the clamped SwiGLU and A8 quantization of every (row, slot):
// act_codes[slot * inter], act_deltas/act_sums[slot * inter / 32]; gate_out/up_out (optional, both
// or neither) receive the FP32 gate and up products.
struct GateUpView {
    bool operator==(const GateUpView&) const = default;
    const void* gate = nullptr;
    const void* up = nullptr;
    std::uint64_t expert_stride_bytes = 0;
    std::uint64_t row_bytes = 0;
    std::uint32_t hidden = 0;
    std::uint32_t inter = 0;
    RoutesView routes;
    const std::int8_t* codes = nullptr;
    const float* deltas = nullptr;
    float limit = 10.0F;
    float* gate_out = nullptr;
    float* up_out = nullptr;
    std::int8_t* act_codes = nullptr;
    float* act_deltas = nullptr;
    std::int32_t* act_sums = nullptr;
    std::uint32_t table[4] = {0, 0, 0, 0};  // WeightFormat::cb4: the 16-entry int8 table
    ResidentRoutesView resident{};
};

// Same values and bits; row r of the output at codes + r * pitch, deltas / sums + r * (pitch / 32) (pitch >= width, a
// multiple of 32; strix::a8_row_pitch(width) avoids the aliasing row pitches). Input row r stays at values + r * width.
void enqueue_quantize_a8(const float* values, std::uint32_t width, std::uint32_t rows, std::uint32_t pitch, std::int8_t* codes,
                         float* deltas, std::int32_t* sums, void* stream);
void enqueue_routes_product(WeightFormat format, const RoutesProductView& view, void* stream);
// Native routed pair, 5120 x 2304, canonical A8 slot intermediates.
void enqueue_short_b17(const GateUpView& gate, const RoutesProductView& down, void* stream);
void enqueue_gate_up(WeightFormat format, const GateUpView& view, void* stream);

} // namespace strix::ds41
